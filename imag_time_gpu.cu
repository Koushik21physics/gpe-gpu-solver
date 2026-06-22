#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <cufft.h>
#include <cuComplex.h>
#include <curand_kernel.h>
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>

const double PI = 3.141592653589793;

// ---------- New kernels and helpers for dipolar ----------
__global__ void phaseImprintDarkSoliton(
    cuDoubleComplex* d_Psi,
    int NX, int NY,
    double DY)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= NX || j >= NY) return;

    int idx = i * NY + j;

    // compute y relative to center
    double y = (j - NY / 2.0) * DY;

    // magnitude of ψ
    double re = d_Psi[idx].x;
    double im = d_Psi[idx].y;
    double mag = sqrt(re * re + im * im);

    // set ψ = ±|ψ|
    double sign = (y > 0.0) ? -1.0 : 1.0;
    d_Psi[idx].x = sign * mag;
    d_Psi[idx].y = 0.0;  // remove any imaginary part — purely real
}

__global__ void projectOddParityY(cuDoubleComplex* d_Psi, int NX, int NY)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int SIZE = NX * NY;
    if (idx >= SIZE) return;

    int i = idx / NY;
    int j = idx % NY;

    // Mirror index consistent with y = (j - NY/2.0)*DY  ->  j_m = NY - j
    int jm = NY - j;

    // Unpaired boundary point (j=0 -> jm=NY, out of range): force to zero
    if (jm >= NY) {
        d_Psi[idx].x = 0.0;
        d_Psi[idx].y = 0.0;
        return;
    }

    // For even NY, j = NY/2 is the y=0 plane -> odd parity => psi=0
    if (j == jm) {
        d_Psi[idx].x = 0.0;
        d_Psi[idx].y = 0.0;
        return;
    }

    // One thread per pair
    if (j > jm) return;

    int idxm = i * NY + jm;

    cuDoubleComplex a = d_Psi[idx];
    cuDoubleComplex b = d_Psi[idxm];

    cuDoubleComplex odd_part;
    odd_part.x = 0.5 * (a.x - b.x);
    odd_part.y = 0.5 * (a.y - b.y);

    d_Psi[idx] = odd_part;
    d_Psi[idxm].x = -odd_part.x;
    d_Psi[idxm].y = -odd_part.y;
}

__global__ void computeDensityKernel(const cuDoubleComplex* d_Psi, cuDoubleComplex* d_densityComplex, int NX, int NY)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int SIZE = NX * NY;
    if (idx >= SIZE) return;
    double re = d_Psi[idx].x;
    double im = d_Psi[idx].y;
    double n = re*re + im*im;
    // package density as complex (real part = density, imag = 0)
    d_densityComplex[idx] = make_cuDoubleComplex(n, 0.0);
}

// Multiply complex array (in-place) by a real kernel (elementwise): out[k] = out[k] * Vdd_k[k]
__global__ void complexMulByRealKernel(cuDoubleComplex* d_data, const double* d_kernel, int SIZE)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= SIZE) return;
    double kr = d_kernel[idx];
    cuDoubleComplex v = d_data[idx];
    // multiply both real and imag by kernel (kernel is real)
    d_data[idx].x = v.x * kr;
    d_data[idx].y = v.y * kr;
}

// Create the dipolar kernel in k-space (real-valued) on device
// angle_deg: dipole tilt angle in degrees (same as CPU code's `angle`)
// lambda_trap: Trap::lambda used in CPU code
__global__ void computeVddKernel(double* d_Vdd, int NX, int NY, double DKX, double DKY, double angle_deg, double lambda_trap)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int SIZE = NX * NY;
    if (idx >= SIZE) return;
    int i = idx / NY;
    int j = idx % NY;

    // build kx, ky consistent with how you computed them elsewhere
    double kx = (i < NX/2) ? i * DKX : (i - NX) * DKX;
    double ky = (j < NY/2) ? j * DKY : (j - NY) * DKY;

    double KX2 = kx*kx;
    double KY2 = ky*ky;

    // follow the CPU code:
    double q2 = (KX2 + KY2) * 0.5 / lambda_trap;
    double q = sqrt(q2 + 1.0e-20); // avoid exact zero problems
    double q_d = sqrt(KX2 * 0.5 / lambda_trap);
    // perp_comp and para_comp (same expressions as your CPU version)
    double perp_comp = 2.0 - 3.0 * sqrt(M_PI) * q * exp(q2) * erfc(q);
    double para_comp = -1.0 + 3.0 * sqrt(M_PI) * ( (q_d * q_d) / (q + 1.0e-20) ) * exp(q2) * erfc(q);

    double ang = angle_deg * M_PI / 180.0;
    double val = cos(ang)*cos(ang) * perp_comp + sin(ang)*sin(ang) * para_comp;

    d_Vdd[idx] = val;
}

// Utility kernel to copy real part of complex array into a double array (real)
__global__ void copyComplexRealToDouble(const cuDoubleComplex* d_in, double* d_out, int SIZE)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= SIZE) return;
    d_out[idx] = d_in[idx].x; // assume real part stores desired value
}


// --------------------------
// Normalization kernel
__global__ void normalizeKernel(cuDoubleComplex* d_phi, double scale, int SIZE)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= SIZE) return;
    d_phi[idx].x *= scale;
    d_phi[idx].y *= scale;
}

// --------------------------
// Reduction kernel to compute sum(|ψ|²)
__global__ void computeNorm2D(const cuDoubleComplex* d_psi, double* d_sum, int NX, int NY)
{
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    double temp = 0.0;

    if (idx < NX*NY) {
        cuDoubleComplex val = d_psi[idx];
        temp = val.x*val.x + val.y*val.y;
    }
    sdata[tid] = temp;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid+s];
        __syncthreads();
    }

    if (tid == 0) atomicAdd(d_sum, sdata[0]);
}

// --------------------------
// Scaling kernel
__global__ void scaleWavefunction(cuDoubleComplex* d_psi, double scale, int NX, int NY)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NX*NY) return;
    d_psi[idx].x *= scale;
    d_psi[idx].y *= scale;
}

// --------------------------
// GPU normalization routine
void normalizeDipolarGPU(cuDoubleComplex* d_Psi1,
                       int NX, int NY,
                       double DX, double DY)
{
    int SIZE = NX*NY;
    dim3 block(256);
    dim3 grid((SIZE + block.x - 1)/block.x);

    double *d_sum1;
    cudaMalloc(&d_sum1, sizeof(double)); cudaMemset(d_sum1, 0, sizeof(double));

    computeNorm2D<<<grid, block>>>(d_Psi1, d_sum1, NX, NY);
  
    cudaDeviceSynchronize();
    double h_sum1;
    cudaMemcpy(&h_sum1, d_sum1, sizeof(double), cudaMemcpyDeviceToHost);
    h_sum1 *= DX*DY;
    double normConst1 = 1.0/h_sum1;
    scaleWavefunction<<<grid, block>>>(d_Psi1, sqrt(normConst1), NX, NY);
    cudaFree(d_sum1);
}
// --------------------------
// Imaginary-time kernels & host wrappers
// --------------------------

// Crank-Nicolson kinetic step adapted for imaginary time (real factor).
// Uses x = DT * k^2 / 4  => psi^{n+1} = (1 - x)/(1 + x) * psi^n
__global__ void cudaKineticCNImag(cuDoubleComplex* d_phi,
                                  double DKX, double DKY,
                                  int NX, int NY,
                                  double DT)  // optional damping
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int SIZE = NX * NY;
    if (id >= SIZE) return;

    int i = id / NY;
    int j = id % NY;

    // momentum components (same convention as other kernels)
    double kx = (i < NX/2) ? i * DKX : (i - NX) * DKX;
    double ky = (j < NY/2) ? j * DKY : (j - NY) * DKY;
    double k2 = kx*kx + ky*ky;

    // CN imaginary-time parameter
     double x = (DT * k2) * 0.25; // DT * (k^2/2) * (1/2) -> simplifies to DT*k2/4
    

    // stability guard (avoid negative or NaN)
    if (x < 0.0) x = 0.0;

    double factor = (1.0 - x) / (1.0 + x);

    cuDoubleComplex val = d_phi[id];
    // multiply both real and imag parts (factor is real)
    val.x = val.x * factor;
    val.y = val.y * factor;

    d_phi[id] = val;
}

void KineticStepCNImag(cufftHandle plan,
                       cufftDoubleComplex* d_Phi1,
                       int NX, int NY,
                       double DX, double DY,
                       double DT)
{
    int SIZE = NX * NY;
    dim3 block(256);
    dim3 grid((SIZE + block.x - 1)/block.x);

    // Use PI constant defined above
    double DKX = 2.0 * PI / (NX * DX);
    double DKY = 2.0 * PI / (NY * DY);

    // Forward FFT (density/momentum -> k-space)
    cufftExecZ2Z(plan, d_Phi1, d_Phi1, CUFFT_FORWARD);

    // Apply CN-imaginary factor (real scaling)
    cudaKineticCNImag<<<grid, block>>>(d_Phi1, DKX, DKY, NX, NY, DT);

    // Wait for kernel (required before inverse FFt)
    cudaDeviceSynchronize();

    // Inverse FFT back to real space
    cufftExecZ2Z(plan, d_Phi1, d_Phi1, CUFFT_INVERSE);

    // Normalize FFT scaling
    double scale = 1.0 / (NX * NY);
    normalizeKernel<<<grid, block>>>(d_Phi1, scale, SIZE);
}



double* precomputeDipolarKernelDevice(int NX, int NY, double DX, double DY,
                                      double angle_deg, double lambda_trap)
{
    int SIZE = NX * NY;
    double* d_Vdd_k = nullptr;
    cudaMalloc(&d_Vdd_k, sizeof(double) * SIZE);

    dim3 block(256);
    dim3 grid((SIZE + block.x - 1)/block.x);

    double DKX = 2.0 * PI / (NX * DX);
    double DKY = 2.0 * PI / (NY * DY);

    computeVddKernel<<<grid, block>>>(d_Vdd_k, NX, NY, DKX, DKY,
                                            angle_deg, lambda_trap);
    cudaDeviceSynchronize();

    return d_Vdd_k; // free with cudaFree(d_Vdd_k) when simulation ends
}

double* computeDipolarPotentialGPU(const cuDoubleComplex* d_Psi,
                                   const double* d_Vdd_k,  
                                   int NX, int NY,
                                   double DX, double DY,
                                   cufftHandle plan)
{
    int SIZE = NX * NY;
    dim3 block(256);
    dim3 grid((SIZE + block.x - 1)/block.x);

    cuDoubleComplex* d_densityComplex = nullptr;
    cudaMalloc(&d_densityComplex, sizeof(cuDoubleComplex) * SIZE);

    computeDensityKernel<<<grid, block>>>(d_Psi, d_densityComplex, NX, NY);
    cudaDeviceSynchronize();

    // Forward FFT (density)
    cufftExecZ2Z(plan, (cufftDoubleComplex*)d_densityComplex,
                        (cufftDoubleComplex*)d_densityComplex,
                        CUFFT_FORWARD);
    cudaDeviceSynchronize();

    // Multiply FFT by precomputed dipolar kernel
    complexMulByRealKernel<<<grid, block>>>(d_densityComplex, d_Vdd_k, SIZE);
    cudaDeviceSynchronize();

    // Inverse FFT
    cufftExecZ2Z(plan, (cufftDoubleComplex*)d_densityComplex,
                        (cufftDoubleComplex*)d_densityComplex,
                        CUFFT_INVERSE);
    cudaDeviceSynchronize();

    // Normalize inverse FFT
    double scale = 1.0 / (NX * NY);
    normalizeKernel<<<grid, block>>>(d_densityComplex, scale, SIZE);
    cudaDeviceSynchronize();

    // Extract real part → dipolar potential
    double* d_Vdip = nullptr;
    cudaMalloc(&d_Vdip, sizeof(double) * SIZE);
    copyComplexRealToDouble<<<grid, block>>>(d_densityComplex, d_Vdip, SIZE);
    cudaDeviceSynchronize();

    cudaFree(d_densityComplex);
    return d_Vdip;
}


// small device helper: multiply complex by scalar i*kx (for ∂/∂x) or i*ky (for ∂/∂y)
__global__ void multiplyByIKxIKy(const cuDoubleComplex* inK,
                                 cuDoubleComplex* outK,
                                 double dkx, double dky,
                                 int NX, int NY,
                                 bool doX) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= NX || j >= NY) return;
    int idx = i * NY + j;

    // build kx, ky (same convention as other code)
    double kx = (i < NX/2) ? i * dkx : (i - NX) * dkx;
    double ky = (j < NY/2) ? j * dky : (j - NY) * dky;

    double factor = doX ? kx : ky;
    // multiply by i * factor  -> (a + i b) * (0 + i*factor) = (-b*factor) + i*(a*factor)
    double a = inK[idx].x;
    double b = inK[idx].y;
    outK[idx].x = -b * factor;
    outK[idx].y =  a * factor;
}

// kernel to compute |dPsiX|^2 + |dPsiY|^2, and n, and compose local energy & mu densities
__global__ void computeLocalDensitiesAndE(const cuDoubleComplex* d_Psi,
                                          const cuDoubleComplex* d_dPx, // real-space after inverse FFT, normalized
                                          const cuDoubleComplex* d_dPy,
                                          const double* d_Vdip,         // dipolar potential in real space
                                          const cuDoubleComplex* d_Vc,  // external potential as complex (real in .x)
                                          double* e_local,
                                          double* mu_local,
                                          int NX, int NY,
                                          double g, double g_dd, double g_LHY)
{
    int idx1D = blockIdx.x * blockDim.x + threadIdx.x;
    int N = NX * NY;
    if (idx1D >= N) return;

    // wavefunction
    double re = d_Psi[idx1D].x;
    double im = d_Psi[idx1D].y;
    double n = re*re + im*im;

    // gradients (already normalized after inverse FFT)
    double dpx_re = d_dPx[idx1D].x;
    double dpx_im = d_dPx[idx1D].y;
    double dpy_re = d_dPy[idx1D].x;
    double dpy_im = d_dPy[idx1D].y;
    double grad2 = (dpx_re*dpx_re + dpx_im*dpx_im) + (dpy_re*dpy_re + dpy_im*dpy_im);

    // external potential
    double V = d_Vc[idx1D].x;

    double Vdip = 0.0;
    if (d_Vdip) Vdip = d_Vdip[idx1D];

    // energy densities
    double e_kin_local = 0.5 * grad2;            // E_kin local density
    double e_pot_local = V * n;                 // external potential
    double e_contact  = 0.5 * g * n * n;
    double e_dipolar  = 0.5 * g_dd * n * Vdip;
    double e_LHY      = (2.0/5.0) * g_LHY * pow(n, 2.5);

    e_local[idx1D] = e_kin_local + e_pot_local + e_contact + e_dipolar + e_LHY;

    // chemical potential local density as in your CPU code: grad2 + (V + g n + g_dd Vdip + g_LHY n^{1.5}) * n
    double mu_local_val = grad2 + (V + g * n + g_dd * Vdip + g_LHY * pow(n, 1.5)) * n;
    mu_local[idx1D] = mu_local_val;
}

// Kernel that computes per-k kinetic contribution 0.5 * k^2 * |psi_k|^2; writes into out array (double)
__global__ void kineticKspaceDensity(const cuDoubleComplex* d_PsiK,
                                     double* out_k,
                                     double dkx, double dky,
                                     int NX, int NY)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= NX || j >= NY) return;
    int idx = i * NY + j;

    double kx = (i < NX/2) ? i * dkx : (i - NX) * dkx;
    double ky = (j < NY/2) ? j * dky : (j - NY) * dky;
    double k2 = kx*kx + ky*ky;

    double re = d_PsiK[idx].x;
    double im = d_PsiK[idx].y;
    double mod2 = re*re + im*im;

    // kinetic spectral density (note: cuFFT forward is unnormalized)
    // K_k = 0.5 * k^2 * |psi_k|^2
    out_k[idx] = 0.5 * k2 * mod2;
}



// Non-derivative imaginary-time step: apply exponential decay e^{-dt * V_loc}
// V_loc includes trap, contact, dipolar, LHY terms (same structure as NonDerivativeStepDipole)
__global__ void NonDerivativeStepImag(
    cuDoubleComplex* d_Phi1,
    const cuDoubleComplex* V1,
    const double* d_Vdip,
    int NX, int NY,
    double dt,
    double g,
    double gdd,
    double g_LHY)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int SIZE = NX * NY;
    if (id >= SIZE) return;

    cuDoubleComplex psi1 = d_Phi1[id];

    double n1 = psi1.x*psi1.x + psi1.y*psi1.y;

    // local potential: external + contact
    double V1_loc = V1[id].x + g * n1;

    // add dipolar potential
    if (d_Vdip != nullptr) {
        V1_loc += gdd * d_Vdip[id];
    }

    // LHY contribution (2D model: g_LHY * n^{3/2}) -- verify scaling with your CPU code
    if (g_LHY != 0.0) {
        double n32 = 0.0;
        if (n1 > 0.0) n32 = pow(n1, 1.5);
        V1_loc += g_LHY * n32;
    }

    // Apply imaginary-time damping (real scalar)
    double factor = exp(-dt * V1_loc);

    // Multiply both components by factor (decay)
    cuDoubleComplex newpsi;
    newpsi.x = psi1.x * factor;
    newpsi.y = psi1.y * factor;

    d_Phi1[id] = newpsi;
}


// --------------------------



// --------------------------
// Real-time propagation routine
void ImaginaryTimePropagationDipole(
    cufftDoubleComplex* d_Phi1,
    cufftDoubleComplex* d_V1,
    int NX, int NY,
    double DX, double DY,
    double dt,
    int numIterations,
    double g, double g_dd, double g_LHY,
    double dipole_angle_deg, double lambda_trap)   // optional small damping in k-space
{
    int SIZE = NX * NY;
    dim3 block(256);
    dim3 grid((SIZE + block.x - 1)/block.x);

    // Reuse one cufft plan for all FFTs
    cufftHandle plan;
    cufftPlan2d(&plan, NX, NY, CUFFT_Z2Z);

    // Precompute dipolar kernel once (k-space) and keep it on device
    double* d_Vdd_k = precomputeDipolarKernelDevice(NX, NY, DX, DY,
                                                    dipole_angle_deg, lambda_trap);

    // Allocate a reusable buffer for the dipolar potential in real space
    double* d_Vdip = nullptr;
    cudaMalloc(&d_Vdip, sizeof(double) * SIZE);

  phaseImprintDarkSoliton<<<grid, block>>>((cuDoubleComplex*)d_Phi1, NX, NY, DY);
 
    // Keep current computeDipolarPotentialGPU and just copy into d_Vdip each time here:
    for (int step = 0; step < numIterations; ++step)
{
       // phaseImprintDarkSoliton<<<grid, block>>>((cuDoubleComplex*)d_Phi1, NX, NY, DY);
        // 1) Compute dipolar potential into a newly allocated pointer (current helper returns newly allocated d_Vdip)
        //    We'll get a temporary pointer then copy into reusable buffer and free temp to avoid many large allocations.
        double* d_Vdip_temp = computeDipolarPotentialGPU((const cuDoubleComplex*)d_Phi1,
                                                         d_Vdd_k, NX, NY, DX, DY, plan);

        // copy into preallocated d_Vdip for stability/consistency
        cudaMemcpy(d_Vdip, d_Vdip_temp, sizeof(double) * SIZE, cudaMemcpyDeviceToDevice);
        cudaFree(d_Vdip_temp);

        // 2) Non-derivative imaginary-time step (uses dipolar potential)
        NonDerivativeStepImag<<<grid, block>>>(
            (cuDoubleComplex*)d_Phi1,
            (const cuDoubleComplex*)d_V1,
            d_Vdip,
            NX, NY, dt,
            g, g_dd, g_LHY);
        // No need to sync here unless debugging; CUFFT will synchronize later.

        // 3) Kinetic CN imaginary-time step (forward FFT -> multiply -> backward)
        KineticStepCNImag(plan, (cufftDoubleComplex*)d_Phi1, NX, NY, DX, DY, dt);

        // Imprit  Dark soliton 

        projectOddParityY<<<grid, block>>>((cuDoubleComplex*)d_Phi1, NX, NY);

        // 4) Normalize (ensure ||psi|| = 1)
        normalizeDipolarGPU((cuDoubleComplex*)d_Phi1, NX, NY, DX, DY);
    }

    // cleanup
    cufftDestroy(plan);
    cudaFree(d_Vdip);
    cudaFree(d_Vdd_k);
}

// ======================================================
// Device kernel: compute all local energy contributions
// ======================================================
__global__ void computeEnergyContribKernel(
    const cuDoubleComplex* psi,
    const cuDoubleComplex* dPx,
    const cuDoubleComplex* dPy,
    const cuDoubleComplex* Vtrap,
    const double* Vdip,
    double* eKin, double* ePot, double* eC, double* eDD, double* eLHY,
    double* eTot, double* muLoc,
    int N, double g, double g_dd, double g_LHY)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double re = psi[idx].x, im = psi[idx].y;
    double n  = re * re + im * im;

    double dpxr = dPx[idx].x, dpxi = dPx[idx].y;
    double dpyr = dPy[idx].x, dpyi = dPy[idx].y;
    double grad2 = (dpxr * dpxr + dpxi * dpxi) + (dpyr * dpyr + dpyi * dpyi);

    double V  = Vtrap[idx].x;
    double Vd = (Vdip ? Vdip[idx] : 0.0);

    double ek = 0.5 * grad2;
    double ep = V * n;
    double ec = 0.5 * g * n * n;
    double ed = 0.5 * g_dd * n * Vd;
    double el = (2.0 / 5.0) * g_LHY * pow(n, 2.5);
    double e_sum = ek + ep + ec + ed + el;

    double mu_local = 0.5 *grad2 + (V + g * n + g_dd * Vd + g_LHY * pow(n, 1.5)) * n;

    eKin[idx] = ek;
    ePot[idx] = ep;
    eC[idx]   = ec;
    eDD[idx]  = ed;
    eLHY[idx] = el;
    eTot[idx] = e_sum;
    muLoc[idx]= mu_local;
}


// ======================================================
// Host function: calcMuEnergyGPU
// ======================================================
extern "C" void calcMuEnergyGPU(cufftDoubleComplex* d_Phi,         // wavefunction
                                cufftDoubleComplex* d_Vc,          // potential
                                int NX, int NY,
                                double DX, double DY,
                                double g, double g_dd, double g_LHY,
                                double dipole_angle_deg, double lambda_param,
                                double* mu_out, double* E_out,
                                double* EKin_out, double* EPot_out,
                                double* EContact_out, double* EDip_out, double* ELHY_out)
{
    const size_t N = (size_t)NX * (size_t)NY;
    const size_t bytesC = N * sizeof(cufftDoubleComplex);
    const size_t bytesD = N * sizeof(double);

    cufftHandle plan;
    cufftPlan2d(&plan, NX, NY, CUFFT_Z2Z);

    // --- FFT for kinetic energy
    cufftDoubleComplex *d_PhiK = nullptr;
    cudaMalloc(&d_PhiK, bytesC);
    cufftExecZ2Z(plan, d_Phi, d_PhiK, CUFFT_FORWARD);

    double* d_kdens = nullptr;
    cudaMalloc(&d_kdens, bytesD);

    dim3 b2d(16,16);
    dim3 g2d((NX+15)/16, (NY+15)/16);
    kineticKspaceDensity<<<g2d, b2d>>>(
        (cuDoubleComplex*)d_PhiK, d_kdens,
        2.0*M_PI/(NX*DX), 2.0*M_PI/(NY*DY), NX, NY);
    cudaDeviceSynchronize();

    thrust::device_ptr<double> kd_ptr(d_kdens);
    double ksum = thrust::reduce(kd_ptr, kd_ptr + N, 0.0, thrust::plus<double>());
    double Ekin_tmp = ksum / double(N);

    // --- Gradients (for μ term)
    cufftDoubleComplex *d_dPxK = nullptr, *d_dPyK = nullptr;
    cudaMalloc(&d_dPxK, bytesC);
    cudaMalloc(&d_dPyK, bytesC);

    multiplyByIKxIKy<<<g2d, b2d>>>((cuDoubleComplex*)d_PhiK, (cuDoubleComplex*)d_dPxK,
                                   2.0*M_PI/(NX*DX), 2.0*M_PI/(NY*DY), NX, NY, true);
    multiplyByIKxIKy<<<g2d, b2d>>>((cuDoubleComplex*)d_PhiK, (cuDoubleComplex*)d_dPyK,
                                   2.0*M_PI/(NX*DX), 2.0*M_PI/(NY*DY), NX, NY, false);
    cudaDeviceSynchronize();

    cufftDoubleComplex *d_dPx = nullptr, *d_dPy = nullptr;
    cudaMalloc(&d_dPx, bytesC);
    cudaMalloc(&d_dPy, bytesC);
    cufftExecZ2Z(plan, d_dPxK, d_dPx, CUFFT_INVERSE);
    cufftExecZ2Z(plan, d_dPyK, d_dPy, CUFFT_INVERSE);
    cudaDeviceSynchronize();

    int block1 = 256;
    int grid1 = (N + block1 - 1) / block1;
    normalizeKernel<<<grid1, block1>>>((cuDoubleComplex*)d_dPx, 1.0 / double(N), N);
    normalizeKernel<<<grid1, block1>>>((cuDoubleComplex*)d_dPy, 1.0 / double(N), N);
    cudaDeviceSynchronize();

    // --- Dipolar potential
    double* d_Vdd_k = precomputeDipolarKernelDevice(NX, NY, DX, DY, dipole_angle_deg, lambda_param);
    double* d_Vdip = computeDipolarPotentialGPU(
        (const cuDoubleComplex*)d_Phi, d_Vdd_k, NX, NY, DX, DY, plan);

    // --- Allocate per-point energy arrays
    thrust::device_vector<double> eKin(N), ePot(N), eC(N), eDD(N), eLHY(N), eTot(N), muLoc(N);
    double *pKin = thrust::raw_pointer_cast(eKin.data());
    double *pPot = thrust::raw_pointer_cast(ePot.data());
    double *pC   = thrust::raw_pointer_cast(eC.data());
    double *pDD  = thrust::raw_pointer_cast(eDD.data());
    double *pLHY = thrust::raw_pointer_cast(eLHY.data());
    double *pTot = thrust::raw_pointer_cast(eTot.data());
    double *pMu  = thrust::raw_pointer_cast(muLoc.data());

    // --- Launch global kernel
    computeEnergyContribKernel<<<grid1, block1>>>(
        (const cuDoubleComplex*)d_Phi, (const cuDoubleComplex*)d_dPx,
        (const cuDoubleComplex*)d_dPy, (const cuDoubleComplex*)d_Vc,
        d_Vdip,
        pKin, pPot, pC, pDD, pLHY, pTot, pMu,
        (int)N, g, g_dd, g_LHY);
    cudaDeviceSynchronize();

    // --- Integrate all energy terms
    double scale = DX * DY;
    *EKin_out     = thrust::reduce(eKin.begin(), eKin.end(), 0.0) * scale;
    *EPot_out     = thrust::reduce(ePot.begin(), ePot.end(), 0.0) * scale;
    *EContact_out = thrust::reduce(eC.begin(),   eC.end(),   0.0) * scale;
    *EDip_out     = thrust::reduce(eDD.begin(),  eDD.end(),  0.0) * scale;
    *ELHY_out     = thrust::reduce(eLHY.begin(), eLHY.end(), 0.0) * scale;
    *E_out        = *EKin_out + *EPot_out + *EContact_out + *EDip_out + *ELHY_out;
    *mu_out       = thrust::reduce(muLoc.begin(), muLoc.end(), 0.0) * scale;

    // --- Cleanup
    cudaFree(d_PhiK);
    cudaFree(d_kdens);
    cudaFree(d_dPxK);
    cudaFree(d_dPyK);
    cudaFree(d_dPx);
    cudaFree(d_dPy);
    cudaFree(d_Vdip);
    cudaFree(d_Vdd_k);
    cufftDestroy(plan);
}
