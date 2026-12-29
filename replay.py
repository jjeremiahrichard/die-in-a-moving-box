"""ME314 default project: a square die bouncing inside a moving box."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# q = [box x, box y, box angle, die x, die y, die angle].
# The state is [q, qdot]. Lengths are in metres and angles in radians.
m_box, m_die = 1.60, 0.20
half_width = .91
half_height = .66
side = .36
gravity = 9.81

# inertia of the square die and four thin box walls.
I_die = m_die * side**2 / 6
wall_lengths = 2 * np.array([half_width, half_height])
wall_masses = m_box * wall_lengths / (2 * sum(wall_lengths))
I_box = 2 * np.sum(wall_masses * (
    wall_lengths**2 / 12 + np.array([half_height, half_width])**2
))
M = np.array([m_box, m_box, I_box, m_die, m_die, I_die])

corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
box_vertices = corners * [half_width, half_height]
die_vertices = corners * side / 2
# Inward normals in the box frame: left, right, bottom, top.
normals = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
wall_offsets = np.array([half_width, half_width, half_height, half_height])


# HW6 cell 13, with the numerical two-dimensional rotation from cell 17.
def rotation(angle):
    return np.array([
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)]
    ])


# HW7 cell 16: velocities first, then accelerations.
def dyn(time, s):
    # New: the shaker pushes and turns the box toward a moving target.
    # The shaker supports the box against gravity. The die falls freely.
    target = np.array([0.34 * np.sin(4 * time), 0.22 * np.sin(7 * time),
                       0.24 * np.sin(3.3 * time)])
    force = M[:3] * (65 * (target - s[:3]) - 7 * s[6:9])
    xddot, yddot, thetaddot = force / M[:3]
    return np.array([
        s[6], s[7], s[8], s[9], s[10], s[11],
        xddot, yddot, thetaddot, 0, -gravity, 0
    ])


# HW7 cell 16: Runge-Kutta integration for explicit time dependence.
def integrate(f, xt, dt, time):
    k1 = dt * f(time, xt)
    k2 = dt * f(time + dt/2, xt + k1/2)
    k3 = dt * f(time + dt/2, xt + k2/2)
    k4 = dt * f(time + dt, xt + k3)

    new_xt = xt + (1/6) * (k1 + 2*k2 + 2*k3 + k4)
    return new_xt


# New: evaluate the HW5 wall gap phi for all four die corners and walls.
def wall_gaps(s):
    vertices = die_vertices @ rotation(s[5]).T + s[3:5] - s[:2]
    vertices_in_box = vertices @ rotation(s[2])
    return vertices_in_box @ normals.T + wall_offsets


# HW5 cell 28: test phi at the current and predicted states.
def impact_condition(s, next_s):
    return wall_gaps(s).min() >= 0 and wall_gaps(next_s).min() <= 0


# HW5 cell 26: solve the momentum and energy equations at the impact.
def impact_update(s, vertex, wall):
    # New: differentiate the gap for the selected corner and moving wall.
    n = rotation(s[2]) @ normals[wall]
    r_die = rotation(s[5]) @ die_vertices[vertex]
    r_box = s[3:5] + r_die - s[:2]
    J = np.array([
        -n[0], -n[1], r_box[1] * n[0] - r_box[0] * n[1],
        n[0], n[1], r_die[0] * n[1] - r_die[1] * n[0]
    ])

    # HW5 uses p_plus - p = lambda * J and keeps kinetic energy constant.
    # With constant diagonal M, the nonzero solution can be written directly.
    qdot = s[6:]
    normal_speed = J @ qdot
    if normal_speed >= 0:
        raise RuntimeError("The corner must be approaching the wall at impact.")
    impulse = -2 * normal_speed / (J @ (J / M))
    qdot_plus = qdot + impulse * J / M
    if not np.isclose(J @ qdot_plus, -normal_speed, rtol=1e-10, atol=1e-12):
        raise RuntimeError("The impact did not reverse the normal velocity.")
    return np.concatenate((s[:6], qdot_plus))


# HW5 cell 28: predict a crossing, update velocities, then integrate and store.
# HW7 cell 16 supplies the time array and initial trajectory column.
def simulate(f, x0, tspan, dt, integrate):
    N = int(round((tspan[1] - tspan[0]) / dt))
    tvec = np.linspace(tspan[0], tspan[1], N + 1)
    xtraj = np.zeros((len(x0), N + 1))
    xtraj[:, 0] = x0
    x = np.copy(x0)
    impact_times = []
    contact_gaps = []
    spin_changes = []

    for i in range(N):
        time = tvec[i]
        remaining = dt
        next_x = integrate(f, x, remaining, time)

        while impact_condition(x, next_x):
            # New: bisect the step to find the first wall crossing.
            # lo is inside the box; hi is at or beyond the wall.
            lo, hi = 0.0, remaining
            at_contact, outside = x, next_x
            while hi - lo > 1e-12:
                mid = (lo + hi) / 2
                trial = integrate(f, x, mid, time)
                if wall_gaps(trial).min() > 0:
                    lo, at_contact = mid, trial
                else:
                    hi, outside = mid, trial

            gaps = wall_gaps(outside)
            vertex, wall = np.unravel_index(gaps.argmin(), gaps.shape)
            gap = wall_gaps(at_contact)[vertex, wall]
            if not 0 <= gap <= 1e-9:
                raise RuntimeError(f"Impact state is off the wall by {gap:.3e} m.")

            after = impact_update(at_contact, vertex, wall)
            time += lo
            remaining -= lo
            impact_times.append(time)
            contact_gaps.append(gap)
            spin_changes.append(abs(after[11] - at_contact[11]))
            x = after
            next_x = integrate(f, x, remaining, time)

        x = next_x
        xtraj[:, i + 1] = x

    return tvec, xtraj, impact_times, contact_gaps, spin_changes


# HW7 cell 18: transform two rectangles and put their coordinates in frames.
# The figure dictionary follows HW5 cell 9.
def animate_die(trajectory_array, tvec, impact_times, output, fps):
    N = trajectory_array.shape[1]
    closed = [0, 1, 2, 3, 0]
    box_x, box_y, die_x, die_y = np.zeros((4, 5, N))

    for i in range(N):
        xb, yb, theta_b, xd, yd, theta_d = trajectory_array[:6, i]
        box = box_vertices[closed] @ rotation(theta_b).T + [xb, yb]
        die = die_vertices[closed] @ rotation(theta_d).T + [xd, yd]
        box_x[:, i], box_y[:, i] = box.T
        die_x[:, i], die_y[:, i] = die.T

    data = [
        dict(x=box_x[:, 0].tolist(), y=box_y[:, 0].tolist(),
             mode='lines', name='Box', line=dict(color='blue', width=3)),
        dict(x=die_x[:, 0].tolist(), y=die_y[:, 0].tolist(),
             mode='lines', name='Die', fill='toself',
             line=dict(color='green', width=3)),
        dict(x=[die_x[0, 0]], y=[die_y[0, 0]], mode='markers',
             showlegend=False, marker=dict(color='darkgreen', size=8))
    ]

    frames = []
    for i in range(N):
        count = np.searchsorted(impact_times, tvec[i], side='right')
        frames.append(dict(name=str(i), data=[
            dict(x=box_x[:, i].tolist(), y=box_y[:, i].tolist()),
            dict(x=die_x[:, i].tolist(), y=die_y[:, i].tolist()),
            dict(x=[die_x[0, i]], y=[die_y[0, i]])
        ], layout=dict(title=dict(text=f'Die in a box | {tvec[i]:.2f} s | {count} impacts'))))

    layout = dict(
        title=frames[0]['layout']['title'],
        xaxis=dict(title='World x (m)', range=[box_x.min()-0.2, box_x.max()+0.2],
                   autorange=False),
        yaxis=dict(title='World y (m)', range=[box_y.min()-0.2, box_y.max()+0.2],
                   autorange=False, scaleanchor='x'),
        updatemenus=[dict(type='buttons', showactive=False, buttons=[
            dict(label='Play', method='animate',
                 args=[None, dict(fromcurrent=True, frame=dict(duration=1000/fps, redraw=True),
                                  transition=dict(duration=0))]),
            dict(label='Pause', method='animate',
                 args=[[None], dict(mode='immediate', frame=dict(duration=0, redraw=False),
                                    transition=dict(duration=0))])
        ])]
    )
    figure1 = dict(data=data, layout=layout, frames=frames)

    # New: save the Plotly figure as offline HTML instead of calling iplot.
    from plotly.offline import get_plotlyjs
    plotly_js = get_plotlyjs()

    output.write_text(
        '<!doctype html>\n<meta charset="utf-8">\n<title>ME314 Die in a Box</title>\n'
        '<script>' + plotly_js + '</script>\n'
        '<div id="motion" style="height: min(90vh, 700px)"></div>\n'
        '<script>\nconst figure1 = ' + json.dumps(figure1) + ';\n'
        'Plotly.newPlot("motion", figure1.data, figure1.layout, {responsive: true})'
        '.then(graph => Plotly.addFrames(graph, figure1.frames));\n</script>\n',
        encoding='utf-8'
    )


if __name__ == '__main__':
    folder = Path(__file__).resolve().parent
    fps, steps_per_frame = 30, 32
    dt = 1 / (fps * steps_per_frame)
    s0 = np.array([0, 0, 0, -0.30, 0.20, 0.34,
                   0, 0, 0, 1.10, 0.25, 1.60])
    tvec, traj, impact_times, contact_gaps, spin_changes = simulate(dyn, s0, [0, 12], dt, integrate)

    if not impact_times:
        raise RuntimeError('The default run recorded no impacts.')

    box_motion = np.ptp(traj[:3], axis=1)
    min_gap = min(wall_gaps(s).min() for s in traj.T)
    if min_gap < -1e-8:
        raise RuntimeError(f'Die penetrated a wall by {-min_gap:.6f} m.')

    # HW5 cell 28: plot simulated coordinates against time.
    plt.plot(tvec, traj[2], label='Box angle')
    plt.plot(tvec, traj[5], label='Die angle')
    plt.title('Box and die angles vs. time')
    plt.xlabel('Time (s)')
    plt.ylabel('Angle (rad)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / 'motion.png')
    plt.close()

    animate_die(traj[:, ::steps_per_frame], tvec[::steps_per_frame],
                impact_times, folder / 'animation.html', fps)
    print(f'{len(impact_times)} impacts in {tvec[-1]:.1f} s')
    print(f'Box ranges (x, y, angle): {box_motion.round(3)} m, m, rad')
    print(f'Die angular range: {np.ptp(traj[5]):.3f} rad')
    print(f'Largest impact change in die spin: {max(spin_changes):.3f} rad/s')
    print(f'First impact time: {impact_times[0]:.9f} s')
    print(f'Largest corner-to-wall gap at impact: {max(contact_gaps):.3e} m')
    print(f'Minimum wall clearance at stored states: {min_gap:.3e} m')
    print(f'Saved animation.html and motion.png in {folder}')
