#ifndef IMAG_TIME_GPU_H
#define IMAG_TIME_GPU_H

#include <cuda_runtime.h>
#include <cufft.h>

// Declare your GPU propagation routine here
void ImaginaryTimePropagationDipole(
    cufftDoubleComplex* d_Phi,
    cufftDoubleComplex* d_V,
    int NX, int NY,
    double dx, double dy,
    double dt,
    int numIterations,
    double g, double g_dd, double g_LHY,
    double dipole_angle_degree,
    double lambda_param
);

extern "C" void calcMuEnergyGPU(cufftDoubleComplex* d_Phi,
                                cufftDoubleComplex* d_Vc,
                                int NX, int NY,
                                double DX, double DY,
                                double g, double g_dd, double g_LHY,
                                double dipole_angle_deg, double lambda_param,
                                double* mu_out, double* E_out,
                                double* EKin_out, double* EPot_out,
                                double* EContact_out, double* EDip_out, double* ELHY_out);



#endif // IMAG_TIME_GPU_H
