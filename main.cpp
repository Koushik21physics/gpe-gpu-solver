// main.cpp — Imaginary Time Propagation (Gaussian initial condition)
#include <chrono>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <vector>
#include <complex>
#include <cuda_runtime.h>
#include <cufft.h>
#include <cmath>

#include "constants.h"
#include "imag_time_gpu.h"

using namespace std;

// ---------------- Simulation parameters ----------------
int NX = 128;
int NY = 256;
double DX = 0.2;
double DY = 0.12;
double dt = 0.0001;

double kappa = 5.0;
double lambda_param = 1100./15.0;
double frequency = 15;

double mass = 166.0;
double atomNumber = 40000;
double as = 55.9606;
double add = 65.5;
double dipole_angle_degree = 90.0;

int numIterations = 400000; // fixed number of imaginary-time steps

// Derived quantities
double lengthScale;

double frequencyScale;
double timeTrapFrame;
double factor;
double gammaFactor; 
double g, g_dd, g_LHY;

// ---------------- Function prototypes ----------------
void saveDerivedQuantities(const std::string& filename);
std::vector<double> generateHarmonicPotential(int NX, int NY, double dx, double dy, double kappa);
void computeNorms(const std::vector<std::complex<double>>& psi1, int NX, int NY, double dx, double dy, double& norm);
void initializeGaussianWavefunction(std::vector<std::complex<double>>& psi, int NX, int NY, double dx, double dy, double kappa);
void saveDensityPhaseDat(const std::string& filename, const std::vector<std::complex<double>>& psi);
void readInitialWavefunctions(std::vector<std::complex<double>>& psi1, int NX, int NY);
void saveIntegratedDensityY(const std::string& filename, const std::vector<std::complex<double>>& psi, size_t NX, size_t NY, double dx, double dy);


// =========================================================
//                         MAIN
// =========================================================
int main( int argc, char * argv[])
{
    auto start_time = std::chrono::high_resolution_clock::now();

    int ii = std::atoi(argv[1]);

    as = 55.9606 + 0.00001 * ii;
     //atomNumber = 500000 + 50000*ii;

    // --- Derived quantities ---
    lengthScale    = sqrt(hbar / (mass * AMU * 2.0 * PI * frequency));
    frequencyScale = hbar / (mass * AMU * lengthScale * lengthScale);
    timeTrapFrame  = 1000.0 / (2.0 * PI * frequency);

    factor = (BohrRad / lengthScale) * std::sqrt(2.0 * PI * lambda_param);

    gammaFactor = ((128.0 * std::sqrt(M_PI) / 3.0) * pow(BohrRad / lengthScale, 2.5)) *
                  std::sqrt(2.0 / 5.0) * pow(lambda_param / M_PI, 3.0 / 4.0);

    double epsdd = add / as;
   
    std::cout << factor << std::endl;

    g     =  2.0 * factor * atomNumber * as;
    g_dd  =  2.0 * factor * atomNumber * add;
    g_LHY =  gammaFactor * pow(atomNumber, 1.5) * pow(as, 2.5) * (1.0 + 1.5 * epsdd * epsdd);

    // Save derived quantities
    saveDerivedQuantities("derived_quantities_" + std::to_string(ii) +".txt");

    // --- Allocate host arrays ---
    std::vector<std::complex<double>> h_Psi;
    std::vector<double> h_V;

    // --- Initialize wavefunction and potential ---
    initializeGaussianWavefunction(h_Psi, NX, NY, DX, DY, kappa);
    //readInitialWavefunctions(h_Psi,  NX, NY);
    h_V = generateHarmonicPotential(NX, NY, DX, DY, kappa);

    // --- Allocate device memory ---
    cufftDoubleComplex *d_Phi = nullptr;
    cufftDoubleComplex *d_V = nullptr;
    size_t totalComplexBytes = (size_t)NX * (size_t)NY * sizeof(cufftDoubleComplex);

    cudaMalloc(&d_Phi, totalComplexBytes);
    cudaMalloc(&d_V, totalComplexBytes);

    cudaMemcpy(d_Phi, h_Psi.data(), totalComplexBytes, cudaMemcpyHostToDevice);

    // Copy potential to complex GPU array
    std::vector<cufftDoubleComplex> Vc(NX * NY);
    for (int i = 0; i < NX * NY; ++i)
        Vc[i] = make_cuDoubleComplex(h_V[i], 0.0);
    cudaMemcpy(d_V, Vc.data(), totalComplexBytes, cudaMemcpyHostToDevice);

    // --- Run imaginary-time propagation ---
    ImaginaryTimePropagationDipole(
        d_Phi, d_V,
        NX, NY,
        DX, DY,
        dt,
        numIterations,
        g, g_dd, g_LHY,
        dipole_angle_degree, lambda_param
    );

       // Calculte the Chemical potential and energy

    double mu, Etot, Ekin, Epot, Econtact, Edip, ELHY;

calcMuEnergyGPU(d_Phi, d_V,
                NX, NY, DX, DY,
                g, g_dd, g_LHY,
                dipole_angle_degree, lambda_param,
                &mu, &Etot,
                &Ekin, &Epot, &Econtact, &Edip, &ELHY);

 std::ofstream out("EnergyChemPot_" + std::to_string(ii)+".dat");
 

    out << std::scientific << std::setprecision(10);
    out << "# Energy and Chemical Potential Summary\n";
    out << "E_total     = " << Etot     << "\n";
    out << "E_kin       = " << Ekin     << "\n";
    out << "E_potential = " << Epot     << "\n";
    out << "E_contact   = " << Econtact << "\n";
    out << "E_dipolar   = " << Edip     << "\n";
    out << "E_LHY       = " << ELHY     << "\n";
    out << "mu          = " << mu       << "\n";

    out.close();
    std::cout << "Energy summary written to a file";

    

    // --- Copy result back to host ---
    cudaMemcpy(h_Psi.data(), d_Phi, totalComplexBytes, cudaMemcpyDeviceToHost);

    //std::ostringstream oss;
    //oss << "./data/dyna_" << l << ".bin";

    std::ostringstream oss1;
    oss1 << "Integrated_Ground_" << std::to_string(ii) << ".dat";

    std::ostringstream oss2;
    oss2 << "groundState_" << std::to_string(ii) << ".dat";

    // --- Save final density & phase to .dat file ---
    saveDensityPhaseDat(oss2.str(), h_Psi);
    saveIntegratedDensityY(oss1.str(), h_Psi, NX, NY, DX, DY);


    // --- Cleanup ---
    cudaFree(d_Phi);
    cudaFree(d_V);


    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end_time - start_time;

    std::cout << "\n=====================================\n";
    std::cout << "Total simulation time: "
              << elapsed.count() / 60.0 << " minutes ("
              << elapsed.count() << " seconds)\n";
    std::cout << "=====================================\n";

    return 0;
}


// =========================================================
//                     HELPER FUNCTIONS
// =========================================================

void saveDerivedQuantities(const std::string& filename)
{
    std::ofstream out(filename);
    if(!out) {
        std::cerr << "Error: cannot open file " << filename << " for writing.\n";
        return;
    }

    out << std::scientific << std::setprecision(10);
    out << "# Derived Simulation Parameters\n";
    out << "lengthScale      = " << lengthScale   << "  # (m)\n";
    out << "frequencyScale   = " << frequencyScale << "  # (Hz)\n";
    out << "timeTrapFrame    = " << timeTrapFrame  << "  # (ms)\n";
    out << "g                = " << g << "\n";
    out << "g_dd             = " << g_dd << "\n";
    out << "g_LHY            = " << g_LHY << "\n";
    out << "mass (amu)       = " << mass << "\n";
    out << "lambda           = " << lambda_param << "\n";
    out << "frequency (Hz)   = " << frequency << "\n";
    out << "atomNumber       = " << atomNumber << "\n";
    out << "as, add          = " << as << ", " << add << "\n";
    out << "grid size        = " << NX << " x " << NY << "\n";
    out << "dx, dy           = " << DX << ", " << DY << "\n";
    std::cout << "Derived quantities written to " << filename << "\n";
}


std::vector<double> generateHarmonicPotential(int NX, int NY,
                                              double dx, double dy, double kappa)
{
    std::vector<double> V(NX * NY, 0.0);

    for (int i = 0; i < NX; ++i) {
        double x = (i - NX / 2.0) * dx;
        for (int j = 0; j < NY; ++j) {
            double y = (j - NY / 2.0) * dy;
            double v_pot = 0.5 * (kappa * kappa * x * x + y * y);
            V[i * NY + j] = v_pot;
        }
    }
    return V;
}


void computeNorms(const std::vector<std::complex<double>>& psi1,
                  int NX, int NY, double dx, double dy, double& norm)
{
    double sum = 0.0;
    for (int i = 0; i < NX * NY; ++i)
        sum += std::norm(psi1[i]);
    norm = sum * dx * dy;
}


void initializeGaussianWavefunction(std::vector<std::complex<double>>& psi,
                                    int NX, int NY, double dx, double dy, double kappa)
{
    psi.resize(NX * NY);
    double sigma = 5.0; // width of Gaussian in grid units
    double norm_factor = 1.0 / (2.0 * M_PI * sigma * sigma);
    double y0 = 0.0;
    double w = 3.0;

    for (int i = 0; i < NX; ++i) {
        double x = (i - NX / 2.0) * dx;
        for (int j = 0; j < NY; ++j) {
            double y = (j - NY / 2.0) * dy;
            double factor = pow(sin(4*y), 4.0);
            double y_rel =  y - y0;
            double ty = std::tanh(y_rel / w);

            if ( y > 0. )
                psi[i * NY + j] = std::complex<double>(-1.0 * exp(- 0.5 *(kappa * kappa * x * x + y * y)) *factor, 0.0);
            else 
                psi[i * NY + j] = std::complex<double>( exp(- 0.5 *(kappa * kappa * x * x + y * y)) *factor, 0.0);

        }
    }
}

void saveDensityPhaseDat(const std::string& filename,
                         const std::vector<std::complex<double>>& psi)
{
    std::ofstream out(filename);
    if (!out) {
        std::cerr << "Error: cannot open file " << filename << " for writing.\n";
        return;
    }

    int NX = ::NX;
    int NY = ::NY;

    for (int i = 0; i < NX; ++i) {
        double x = (i - NX / 2.0) * DX;
        for (int j = 0; j < NY; ++j) {
            double y = (j - NY / 2.0) * DY;
            double density = std::norm(psi[i * NY + j]);
            double phase   = std::atan2(std::imag(psi[i * NY + j]), std::real(psi[i * NY + j]));
            out << x << std::setw(16) << y << std::setw(16) << density << std::setw(16) << phase << "\n";
        }
        out << "\n";
    } 
    out.close();
    std::cout << "Saved final density/phase to " << filename << "\n";
}

void readInitialWavefunctions(std::vector<std::complex<double>>& psi1,
                              int NX, int NY)
{
    std::ifstream inFile("groundState1.data");
    if(!inFile) {
        std::cerr << "Error opening file groundState.data\n";
        exit(EXIT_FAILURE);
    }

    psi1.resize(NX*NY);

    double x, y, den, phase;
    for(int i = 0; i < NX; ++i){
        for(int j = 0; j < NY; ++j){
            inFile >> x >> y >> den >> phase;
            int idx = i*NY + j;
            std::complex<double> val = den * std::exp(std::complex<double>(0, phase));
            psi1[idx] = val;
        }
    }
    inFile.close();
}


// Integrate |psi|^2 along x, output as function of y
void saveIntegratedDensityY(const std::string& filename,
                            const std::vector<std::complex<double>>& psi,
                            size_t NX, size_t NY,
                            double dx, double dy)
{
    if (psi.size() != NX * NY) {
        std::cerr << "Error: psi size does not match NX*NY.\n";
        return;
    }

    std::ofstream ofile(filename);
    if (!ofile) {
        std::cerr << "Error: cannot open file " << filename << " for writing.\n";
        return;
    }

// integrate |psi|^2 along x → function of y
for (size_t j = 0; j < NY; ++j)
{
    double sum_density = 0.0;
    for (size_t i = 0; i < NX; ++i)
    {
        size_t idx = i * NY + j;   // 
        sum_density += std::norm(psi[idx]);
    }
    sum_density *= dx;

    double y = (static_cast<double>(j) - NY / 2.0) * dy;
    ofile << y << std::setw(16) << sum_density << "\n";
}

}
