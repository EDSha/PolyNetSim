import sys
from pathlib import Path
root_dir = str(Path(__file__).parent.parent)
sys.path.insert(0, root_dir)

import numpy as np
import matplotlib.pyplot as plt
from polynetsim.core.particle import Particle, ParticleType
from polynetsim.core.reactor import Reactor, ReactorConfig

def main():
    box_size = 5.0
    config = ReactorConfig(size=(box_size, box_size, box_size), temperature=1.0)
    config.params.reaction.avg_monomer_radius = 0.3
    config.params.lj.epsilon = 0.0
    config.params.bond.stiffness = 1000.0
    config.params.bond.length = 0.5

    # Расчёт микроскопической константы скорости роста
    V_reactor_l = box_size**3 * 1e-24
    NA = 6.022e23
    kp_macro = 6.4e3  # л/(моль·с)
    kp_micro = kp_macro / (NA * V_reactor_l)
    config.params.reaction.kp_micro = kp_micro
    config.params.reaction.kd_micro = 7.1e-5

    reactor = Reactor(config)

    # Радикал в центре
    rad = Particle(id=0, ptype=ParticleType.SIM_RADICAL,
                   position=np.array([box_size/2, box_size/2, box_size/2]),
                   velocity=np.zeros(3), mass=1.0, radius=0.3,
                   chain_id=1, is_free=False)
    reactor.add_particle(rad)

    # Вычисляем N_max_global (идеальное число блуждающих частиц)
    N_max_global, _ = reactor.estimate_available_particles(0, return_positions=False)
    config.params.reaction.N_max_global = N_max_global
    print(f"N_max_global = {N_max_global}")

    # Начальное количество мономеров (неявных)
    n_monomers = 5
    reactor.monomer_count = n_monomers

    # Начальная визуализация
    print("Начальное состояние (только радикал). Нажмите Enter для продолжения...")
    reactor.plot(step=0, show_connections=True)
    input()  # ждём нажатия Enter

    # Цикл реакций
    dt = 0.01  # шаг по согласованию с test_growth.py / test_initiation.py
    for step in range(1, n_monomers + 1):
        reactor.react(dt)  # kMC (материализация мономера)
        reactor.update_grid()
        print(f"После реакции {step}: мономеров осталось {reactor.monomer_count}")
        print("Закройте окно или нажмите Enter для следующего шага...")
        reactor.plot(step=step, show_connections=True)
        input()

    print("Моделирование завершено.")

if __name__ == "__main__":
    main()