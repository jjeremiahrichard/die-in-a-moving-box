"""ME314 Final project (default): a square die bouncing inside a moving box."""

import matplotlib.pyplot as plt
import numpy as np

import plotly.graph_objects as go


# q = [box x, box y, box angle, die x, die y, die angle].
# The state is [q, qdot]. Lengths are in metres and angles in radians.

m_box, m_die = .226796, 0.007087
half_width = .0508 # 2" : half of a 4 in interior width
half_height = 0.0381 # 1.5" : half of  a 3 in interior height
side = 0.022225 # 7/8" die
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

# These are Inward normals in the box frame: left, right, bottom, top.

normals = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
wall_offsets = np.array([half_width, half_width, half_height, half_height])


def rotation(angle):
    return np.array([
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)]
    ])


# Motionof the box and die between impacts
def dyn(time, s):
    # Move the box up to 1 inch sideways and 1/2 inch vertically

    target = np.array([0.0254 * np.sin(4 * time), 
                       0.0127 * np.sin(7 * time),
                       0.24 * np.sin(3.3 * time)])
    
    force = M[:3] * (65 * (target - s[:3]) - 7 * s[6:9])

    xddot, yddot, thetaddot = force / M[:3]

    return np.array([
        s[6], s[7], s[8], s[9], s[10], s[11],
        xddot, yddot, thetaddot, 0, -gravity, 0
    ])


# Runge-Kutta integration for explicit time dependence.
def integrate(f, xt, dt, time):
    k1 = dt * f(time, xt)
    k2 = dt * f(time + dt/2, xt + k1/2)
    k3 = dt * f(time + dt/2, xt + k2/2)
    k4 = dt * f(time + dt, xt + k3)

    new_xt = xt + (1/6) * (k1 + 2*k2 + 2*k3 + k4)
    return new_xt


# Find each die corner's distance from each box wall
def wall_gaps(s):
    vertices = die_vertices @ rotation(s[5]).T + s[3:5] - s[:2]
    vertices_in_box = vertices @ rotation(s[2])
    return vertices_in_box @ normals.T + wall_offsets


# Check whether a die corner reaches a wall during this time step
def impact_condition(s, next_s):
    return wall_gaps(s).min() >= 0 and wall_gaps(next_s).min() <= 0


# Update the box and die velocities when a die corner hits a wall.
def impact_update(s, vertex, wall):
    n = rotation(s[2]) @ normals[wall]
    r_die = rotation(s[5]) @ die_vertices[vertex]
    r_box = s[3:5] + r_die - s[:2]
    J = np.array([
        -n[0], -n[1], r_box[1] * n[0] - r_box[0] * n[1],
        n[0], n[1], r_die[0] * n[1] - r_die[1] * n[0]
    ])

    # Use momentum and energy to find the velocities after impact.
    # The collision changes velocities immediately, but not positions.
    qdot = s[6:]
    normal_speed = J @ qdot
    if normal_speed >= 0:
        raise RuntimeError("The corner must be approaching the wall at impact.")
    impulse = -2 * normal_speed / (J @ (J / M))
    qdot_plus = qdot + impulse * J / M
    if not np.isclose(J @ qdot_plus, -normal_speed, rtol=1e-10, atol=1e-12):
        raise RuntimeError("The impact did not reverse the normal velocity.")
    return np.concatenate((s[:6], qdot_plus))


# Simulate the motion, handle wall impacts, and save the trajectory.
def simulate(f, x0, tspan, dt, integrate):
    N = int(round((tspan[1] - tspan[0]) / dt))
    tvec = np.linspace(tspan[0], tspan[1], N + 1)
    xtraj = np.zeros((len(x0), N + 1))
    xtraj[:, 0] = x0
    x = np.copy(x0)
    impact_times = []
    contact_gaps = []
    spin_changes = []

    time_tolerance = dt / 1000
    gap_tolerance = side /1000

    for i in range(N):
        time = tvec[i]
        remaining = dt
        next_x = integrate(f, x, remaining, time)

        while impact_condition(x, next_x):
            # Find each collision within this time step, update velocities,
            # and continue through the time remaining in the step.

            lo, hi = 0.0, remaining
            at_contact, outside = x, next_x
            while hi - lo > time_tolerance:
                mid = (lo + hi) / 2
                trial = integrate(f, x, mid, time)

                if wall_gaps(trial).min() > 0:
                    lo, at_contact = mid, trial
                else:
                    hi, outside = mid, trial

            gaps = wall_gaps(outside)
            vertex, wall = np.unravel_index(gaps.argmin(), gaps.shape)
            gap = wall_gaps(at_contact)[vertex, wall]
            if not 0 <= gap <= gap_tolerance:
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

# Animate the moving box and bouncing die.
def animate_die(trajectory_array, tvec, impact_times):

    N = trajectory_array.shape[1]
    closed = [0, 1, 2, 3, 0]

    # Store the corners of the box and die at each time
    box_x = np.zeros((5, N))
    box_y = np.zeros((5, N))
    die_x = np.zeros((5, N))
    die_y = np.zeros((5, N))

    for i in range(N):
        xb, yb, theta_b, xd, yd, theta_d = trajectory_array[:6, i]

        box = box_vertices[closed] @ rotation(theta_b).T + [xb, yb]
        die = die_vertices[closed] @ rotation(theta_d).T + [xd, yd]

        box_x[:, i] = box[:, 0]
        box_y[:, i] = box[:, 1]
        die_x[:, i] = die[:, 0]
        die_y[:, i] = die[:, 1]

    # Leave a margin around the box throughout its motion
    margin = half_width / 4
    x_min = box_x.min() - margin
    x_max = box_x.max() + margin
    y_min = box_y.min() - margin
    y_max = box_y.max() + margin

    data = [
        dict(x=box_x[:, 0], y=box_y[:, 0],
             mode='lines', name='Box',
             line=dict(color='blue', width=3)),
        dict(x=die_x[:, 0], y=die_y[:, 0],
             mode='lines', name='Die', fill='toself',
             line=dict(color='green', width=3)),
        dict(x=[die_x[0, 0]], y=[die_y[0, 0]],
             mode='markers', name='Die corner',
             marker=dict(color='darkgreen', size=8))
    ]

    frames = []
    for i in range(N):
        count = np.searchsorted(impact_times, tvec[i], side='right')
        frames.append(dict(
            name=str(i),
            data=[
                dict(x=box_x[:, i], y=box_y[:, i]),
                dict(x=die_x[:, i], y=die_y[:, i]),
                dict(x=[die_x[0, i]], y=[die_y[0, i]])
            ],
            layout=dict(title=f'Die in a Box | {tvec[i]:.2f} s | {count} impacts')
        ))

    layout = dict(
        title='Die in a Box',
        xaxis=dict(title='World x (m)', range=[x_min, x_max]),
        yaxis=dict(title='World y (m)', range=[y_min, y_max],
                   scaleanchor='x'),
        updatemenus=[dict(type='buttons', buttons=[
            dict(label='Play', method='animate',
                 args=[None, {'frame': {'duration': 33, 'redraw': True},
                              'fromcurrent': True}]),
            dict(label='Pause', method='animate',
                 args=[[None], {'frame': {'duration': 0, 'redraw': False},
                                'mode': 'immediate',
                                'transition': {'duration': 0}}])
        ])]
    )

    figure = go.Figure(data=data, layout=layout, frames=frames)
    figure.show()

fps = 30
steps_per_frame = 32
dt = 1 / (fps * steps_per_frame)

# Initial positions and velocities
s0 = np.array([0, 0, 0, 0, 0, 0.34,
               0, 0, 0, 0.10, 0.025, 1.60])

tvec, traj, impact_times, contact_gaps, spin_changes = simulate(
    dyn, s0, [0, 12], dt, integrate
)

if not impact_times:
    raise RuntimeError('The simulation recorded no impacts.')

min_gap = min(wall_gaps(s).min() for s in traj.T)
if min_gap < -1e-8:
    raise RuntimeError(f'Die penetrated a wall by {-min_gap:.6f} m.')

# Plot the box and die angles
plt.plot(tvec, traj[2], label='Box angle')
plt.plot(tvec, traj[5], label='Die angle')
plt.title('Box and die angles vs. time')
plt.xlabel('Time (s)')
plt.ylabel('Angle (rad)')
plt.legend()
plt.show()

# Display the animation in Colab
animate_die(traj[:, ::steps_per_frame],
            tvec[::steps_per_frame],
            impact_times)

print(f'{len(impact_times)} impacts in {tvec[-1]:.1f} s')
print(f'First impact time: {impact_times[0]:.9f} s')
print(f'Largest corner-to-wall gap at impact: {max(contact_gaps):.3e} m')
print(f'Minimum wall clearance at stored states: {min_gap:.3e} m')