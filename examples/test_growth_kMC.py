import sys
from pathlib import Path
root_dir = str(Path(__file__).parent.parent)
sys.path.insert(0, root_dir)

import numpy as np
import pyvista as pv
from polynetsim.core.particle import Particle, ParticleType
from polynetsim.core.reactor import Reactor, ReactorConfig

def main():
    box_size = 5.0
    config = ReactorConfig(size=(box_size, box_size, box_size), temperature=1.0)
    config.params.reaction.avg_monomer_radius = 0.3
    config.params.lj.epsilon = 0.0
    config.params.bond.stiffness = 1000.0
    config.params.bond.length = 0.5

    V_reactor_l = box_size**3 * 1e-24
    NA = 6.022e23
    kp_macro = 6.4e3
    kp_micro = kp_macro / (NA * V_reactor_l)
    config.params.reaction.kp_micro = kp_micro
    config.params.reaction.kd_micro = 7.1e-5

    reactor = Reactor(config)

    # Создаём радикал
    rad = Particle(id=0, ptype=ParticleType.SIM_RADICAL,
                   position=np.array([box_size/2, box_size/2, box_size/2]),
                   velocity=np.zeros(3), mass=1.0, radius=0.3,
                   chain_id=1, is_free=False)
    reactor.add_particle(rad)

    # Добавляем экранирующие частицы (опционально)
    # ...

    # Устанавливаем начальное число мономеров
    n_monomers = 10
    reactor.monomer_count = n_monomers

    # Вызываем несколько реакций роста
    dt = 0.01  # шаг по согласованию с test_growth.py / test_initiation.py
    for _ in range(5):
        reactor.react(dt)  # kMC
        # После каждой реакции можно обновить сетку и визуализировать
        reactor.update_grid()
        # reactor.plot(step=...)  # опционально

    # Визуализация конечного состояния
    reactor.update_grid()
    reactor.plot(step=0, show_connections=True)

if __name__ == "__main__":
    main()