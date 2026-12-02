import MLJ as mlj
import numpy as np

mlj.config.temperatures_K = np.array([300.0])

state = mlj.State(name="S1", energy=1.6)
transition = mlj.Transition(state, lambda_inner=0.05, lambda_outer=0.10)
system = mlj.StateSystem(transition)
mlj.plot_Absorbance(system, normalise="each", label="absorption")
mlj.plot_PL(system, normalise="each", label="PL")
mlj.show()
E = system.photon_energies
abs_peak = E[np.argmax(system.absorbance[:, 0])]
pl_peak = E[np.argmax(system.emission_photoluminescence[:, 0])]
print(f"absorption peak = {abs_peak:.3f} eV")
print(f"PL peak         = {pl_peak:.3f} eV")
print(f"Stokes shift    = {abs_peak - pl_peak:.3f} eV")

for lambda_inner, lambda_outer in [(0.005, 0.005), (0.02, 0.02), (0.05, 0.10), (0.10, 0.20)]:
    st = mlj.State(name="S1", energy=1.6)
    sy = mlj.StateSystem(mlj.Transition(st, lambda_inner=lambda_inner,
                                          lambda_outer=lambda_outer))
    a = sy.photon_energies[np.argmax(sy.absorbance[:, 0])]
    p = sy.photon_energies[np.argmax(sy.emission_photoluminescence[:, 0])]
    print(f"lambda = ({lambda_inner:.3f}, {lambda_outer:.3f}) eV -> shift = {a - p:.3f} eV")