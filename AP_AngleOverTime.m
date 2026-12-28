% foucault_pendulum.m
% Simulation of a Foucault pendulum with air drag and Coriolis/centrifugal effects

clear; clc; close all;

%% Parameters
g = 9.81;
L = 5;                 % L is the length of the pendulum
gamma = 0.1;           % friction parameter
V0 = [3; 0; 0.1; 1];      % initial condition [x0; vx0; y0; vy0]
dt = 0.00001;             % integration time step
fig_dt = 0.01;          % time intervals between data output for figures
t0 = 0;
t_end = 50;
m = 28;
omega = 2 * pi / 86400;
Re = 6.371e6;
sigma = deg2rad(90);
%sigma = deg2rad(41.15);
% sigma = deg2rad(138.85);

%% Integration
% Define anonymous function handle to pass parameters cleanly to the ODE
ode_rhs = @(t, V) F(t, V, g, L, gamma, m, omega, Re, sigma);

% Perform fixed-step RK4 integration
[t_list, V_list] = runge_kutta_4_system(ode_rhs, V0, t0, t_end, dt, fig_dt);

%% Post-Processing & Precession Calculation
x_list  = V_list(:, 1);
dx_list = V_list(:, 2);
y_list  = V_list(:, 3);
dy_list = V_list(:, 4);

r = sqrt(x_list.^2 + y_list.^2);
r_dot = (x_list .* dx_list + y_list .* dy_list) ./ r;

% Find indices where radial velocity transitions from positive to <= 0 (apogees)
turning_points = find((r_dot(1:end-1) > 0) & (r_dot(2:end) <= 0));

angle_1 = atan2(y_list(1), x_list(1));
angle_2 = atan2(y_list(turning_points(end)), x_list(turning_points(end)));

% Using bob position at turning point to measure its angle relative to the
% positive x-axis
angles = atan2(y_list(turning_points), x_list(turning_points))';

% Half the turning points are across from the rest point, we reflect the
% angle to avoid spurious precession results.
even_angles = angles(2:2:end);
pos_mask = even_angles > 0;
even_angles(pos_mask) = even_angles(pos_mask) - pi;
even_angles(~pos_mask) = even_angles(~pos_mask) + pi;
angles(2:2:end) = even_angles;

% We calculate the angle of each turning point from the previous one
angles = angles - [angles(1), angles(1:end-1)];

% Correcting erroneous angle difference arising when the bob precesses over
% the negative x-axis.
angles(angles < -pi) = angles(angles < -pi) + 2*pi;
angles(angles > pi) = angles(angles > pi) - 2*pi;

% The total precession angles at a given turning point is the sum of angle
% differences of all previous turning points, achieved by multiplying the 
% array of angle differences by an upper triangular matrix.
angles_sum = angles * triu(ones(length(angles)));

% Creating a list of time values corresponding to each turning point
t_vals = t_list(turning_points);


%% Plot x, y Trajectory
fig = figure('Color', 'w');
legend_str = sprintf('$(x_0, y_0) = (%g, %g)$\n$(\\dot{x}_0, \\dot{y}_0) = (%g, %g)$\n$\\gamma = %g$', ...
    V0(1), V0(3), V0(2), V0(4), gamma);
plot(t_vals, angles_sum, 'LineWidth', 1.2, 'DisplayName', legend_str);
ax = gca;
ax.FontSize = 14;
xlabel('Time', 'FontSize', 20);
ylabel('Precession Angle', 'FontSize', 20);
legend('Location', 'northwest', 'FontSize', 14, 'Interpreter', 'latex');
grid on;

% saveas(gcf, 'Question5_2.png');

%% Local Functions

function eq = F(~, V, g, L, gamma, m, omega, Re, sigma)
    % Right-hand side of dV/dt = F(t, V)
    % V = [x; vx; y; vy]
    eq = zeros(4, 1);
    x  = V(1);
    vx = V(2);
    y  = V(3);
    vy = V(4);
    
    denom_z = sqrt(L^2 - x^2 - y^2);
    z  = -denom_z;
    vz = (x * vx + y * vy) / denom_z; % calculated from directly differentiating z
    
    Eqx =  2 * omega * cos(sigma) * vy + omega^2 * Re * cos(sigma) * sin(sigma) - (gamma / m) * abs(vx) * vx;
    Eqy = -2 * omega * sin(sigma) * vz - 2 * omega * cos(sigma) * vx - (gamma / m) * abs(vy) * vy;
    Eqz =  2 * omega * sin(sigma) * vy - g - (gamma / m) * abs(vz) * vz;
    
    common_denom = L^2 + x^2 + y^2;
    ang_term = ((vx * y - vy * x)^2 - L^2 * (vx^2 + vy^2)) / (z^2);
    
    eq(1) = vx;
    eq(2) = (1 / common_denom) * (Eqx * (L^2 + y^2 - x^2) - 2 * Eqy * x * y - Eqz * x * z + x * ang_term);
    eq(3) = vy;
    eq(4) = (1 / common_denom) * (Eqy * (L^2 + x^2 - y^2) - 2 * Eqx * x * y - Eqz * y * z + y * ang_term);
end

function [t_out, V_out] = runge_kutta_4_system(rhs_func, V0, t0, t_end, dt, fig_dt)
    % Standard 4th-Order Runge-Kutta solver matching fixed-step Python behavior
    num_steps = round((t_end - t0) / dt);
    save_interval = round(fig_dt / dt);
    num_saved = floor(num_steps / save_interval) + 1;
    
    t_out = zeros(num_saved, 1);
    V_out = zeros(num_saved, length(V0));
    
    t = t0;
    V = V0(:);
    
    t_out(1) = t;
    V_out(1, :) = V.';
    save_idx = 2;
    
    for step = 1:num_steps
        k1 = rhs_func(t, V);
        k2 = rhs_func(t + 0.5 * dt, V + 0.5 * dt * k1);
        k3 = rhs_func(t + 0.5 * dt, V + 0.5 * dt * k2);
        k4 = rhs_func(t + dt, V + dt * k3);
        
        V = V + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4);
        t = t + dt;
        
        if mod(step, save_interval) == 0 && save_idx <= num_saved
            t_out(save_idx) = t;
            V_out(save_idx, :) = V.';
            save_idx = save_idx + 1;
        end
    end
end