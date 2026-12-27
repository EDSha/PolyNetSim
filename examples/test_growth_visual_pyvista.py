import sys
from pathlib import Path
root_dir = str(Path(__file__).parent.parent)
sys.path.insert(0, root_dir)

import numpy as np
import pyvista as pv
from polynetsim.core.particle import Particle, ParticleType
from polynetsim.core.reactor import Reactor, ReactorConfig

def plot_pyvista(reactor, step):
    """3D-визуализация реактора с помощью PyVista."""
    plotter = pv.Plotter()
    
    # Контур реактора (прозрачный куб)
    bounds = [0, reactor.config.size[0], 0, reactor.config.size[1], 0, reactor.config.size[2]]
    outline = pv.Box(bounds=bounds)
    plotter.add_mesh(outline, color='black', style='wireframe', line_width=2)
    
    # Частицы
    for p in reactor.particles:
        # Определяем цвет в зависимости от типа
        if p.ptype == ParticleType.SIM_RADICAL:
            color = 'red'
        elif p.ptype == ParticleType.SIM_VINYL:
            color = 'green'
        elif p.ptype == ParticleType.SIM_BACKBONE:
            color = 'gray'
        else:
            color = 'blue'  # на случай других типов
        sphere = pv.Sphere(radius=p.radius, center=p.position)
        plotter.add_mesh(sphere, color=color, opacity=0.8, smooth_shading=True)
    
    # Связи (цилиндры)
    for i, j in reactor.bonds:
        p1 = reactor.particles[i].position
        p2 = reactor.particles[j].position
        direction = p2 - p1
        length = np.linalg.norm(direction)
        if length > 0:
            cylinder = pv.Cylinder(center=(p1 + p2)/2, direction=direction, radius=0.05, height=length)
            plotter.add_mesh(cylinder, color='black')
    
    # Явные метки: add_legend() без них не работает в pyvista 0.49
    legend_map = {
        ParticleType.SIM_RADICAL: ('Радикал', 'red'),
        ParticleType.SIM_VINYL: ('Винильная группа', 'green'),
        ParticleType.SIM_BACKBONE: ('Остов', 'gray'),
    }
    entries = [[label, color] for ptype, (label, color) in legend_map.items()
               if any(p.ptype == ptype for p in reactor.particles)]
    if not entries:
        entries = [['Другие типы', 'blue']]
    plotter.add_legend(entries)
    plotter.show()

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

    # Вычисляем N_max_global
    N_max_global, _ = reactor.estimate_available_particles(0, return_positions=False)
    config.params.reaction.N_max_global = N_max_global
    print(f"N_max_global = {N_max_global}")

    # Начальное количество мономеров
    n_monomers = 5
    reactor.monomer_count = n_monomers

    # Начальная визуализация (только радикал)
    print("Начальное состояние. Закройте окно PyVista, чтобы продолжить...")
    plot_pyvista(reactor, step=0)

    # Цикл реакций
    dt = 0.01  # шаг по согласованию с test_growth.py / test_initiation.py
    for step in range(1, n_monomers + 1):
        reactor.react(dt)  # kMC (материализация мономера)
        reactor.update_grid()
        print(f"После реакции {step}: мономеров осталось {reactor.monomer_count}")
        print("Закройте окно PyVista для следующего шага...")
        plot_pyvista(reactor, step=step)

    print("Моделирование завершено.")

if __name__ == "__main__":
    main()