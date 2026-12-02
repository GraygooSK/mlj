import MLJ as mlj
import numpy as np
import matplotlib.pyplot as plt
#import Pylance
mlj.config.temperatures_K = np.linspace(150, 350, 5)
mlj.config.photon_energies = np.linspace(0.9, 2.1, 400)
le = mlj.State(name="LE", energy=1.60, disorder_sigma=0.03)
ct = mlj.State(name="CT", energy=1.45, disorder_sigma=0.05)
trans_le = mlj.Transition(le, oscillator_strength=1.0, lambda_inner=0.05, lambda_outer=0.03)
trans_ct = mlj.Transition(ct, oscillator_strength=0.01, lambda_inner=0.10, lambda_outer=0.10)
trans_transfer = mlj.Transition(le, ct, k_transfer=1e11)   # downhill LE -> CT, in s^-1
system = mlj.StateSystem([trans_le, trans_ct, trans_transfer])
# 1) split the emission into the two states (first temperature)
E = system.photon_energies
i_T = 0
for i, state in enumerate(system.sorted_states):
    y = (system.populations_light[i][i_T]
        * system.rates[i].rate_radiative_spectral[:, i_T])
    plt.plot(E, y, label=state.name)
plt.plot(E, system.emission_photoluminescence[:, i_T], "k--", label="total PL")
plt.xlabel("photon energy (eV)")
plt.ylabel("PL (arb. u.)")
plt.legend()
plt.show()
# 2) how strongly the CT state suppresses the total PL, at each temperature
le_only = mlj.StateSystem([trans_le])
names = [s.name for s in system.sorted_states]
ct_index = names.index("CT")
for i, T in enumerate(system.temperatures):
    total = system.emission_photoluminescence[:, i].sum()
    reference = le_only.emission_photoluminescence[:, i].sum()
    y_ct = (system.populations_light[ct_index][i]
        * system.rates[ct_index].rate_radiative_spectral[:, i])
    print(f"T = {T:5.0f} K: PL(LE+CT)/PL(LE) = {total / reference:6.3%}, "
        f"CT share of PL = {y_ct.sum() / total:6.2%}")