function varargout = plot_imu(filename)
    if nargin < 1 || isempty(filename)
        filename = 'Cam_Speed_1.csv';
    end
    M = readmatrix(filename, 'FileType', 'text', 'Delimiter', ',');
    M = M(:, 1:9);
    M = M(all(isfinite(M), 2), :);
    t   = (M(:, 1) - M(1, 1)) / 1e6;
    acc = M(:, 2:4);            % body-frame acceleration (g)
    gyr = M(:, 5:7);            % body-frame angular rate (deg/s)
    angLog = M(:, 8:9);         % logged roll, pitch (deg), for comparison
    fs  = 1e6 / median(diff(M(:, 1)));   % sample rate
    g0  = 9.80665;
    win = max(3, round(2 * fs));

    [q, eul] = mahony6(t, acc, gyr);
    eul = rad2deg(unwrap(deg2rad(eul)));
    accW   = rotateToWorld(q, acc);       % g, world frame (z up)
    accLin = accW - [0 0 1];              % linear accel, g

    % Yaw has no magnetometer reference and drifts, so world x/y slowly
    % rotate. Re-align horizontal axes to the walking direction instead.
    [accLin(:, 1:2), ~] = alignHeading(accLin(:, 1:2), fs, 4);

    accDyn = accLin * g0;                 % m/s^2
    vel    = cumtrapz(t, accDyn);
    vel    = vel - movmean(vel, win, 1);  % suppress integration drift
    pos    = cumtrapz(t, vel);            % m
    pos    = pos - movmean(pos, win, 1);  % keep motion within ~2 s windows

    [~, name, ext] = fileparts(filename);
    fig = figure('Name', ['IMU log: ' name ext], 'NumberTitle', 'off', 'Color', 'w');
    tl  = tiledlayout(fig, 5, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(tl, sprintf('%s%s   |   %d samples at %.0f Hz   |   %.2f s', ...
          name, ext, numel(t), fs, t(end)), 'Interpreter', 'none', 'FontSize', 11);

    % Linear acceleration (world frame, gravity removed)
    ax(1) = nexttile(tl);
    hold(ax(1), 'on')
    plot(ax(1), t, accLin(:, 1), 'Color', 'r', 'LineWidth', 1.1, 'DisplayName', 'a_{fwd}');
    plot(ax(1), t, accLin(:, 2), 'Color', 'g', 'LineWidth', 1.1, 'DisplayName', 'a_{lat}');
    plot(ax(1), t, accLin(:, 3), 'Color', 'b', 'LineWidth', 1.1, 'DisplayName', 'a_z');
    hold(ax(1), 'off')
    ylabel(ax(1), {'Linear accel (g)', 'heading-aligned'})

    % Velocity
    ax(2) = nexttile(tl);
    hold(ax(2), 'on')
    plot(ax(2), t, vel(:, 1), 'Color', 'r', 'LineWidth', 1.1, 'DisplayName', 'v_{fwd}');
    plot(ax(2), t, vel(:, 2), 'Color', 'g', 'LineWidth', 1.1, 'DisplayName', 'v_{lat}');
    plot(ax(2), t, vel(:, 3), 'Color', 'b', 'LineWidth', 1.1, 'DisplayName', 'v_z');
    hold(ax(2), 'off')
    ylabel(ax(2), 'Velocity (m/s)')

    % Position (relative displacement, cm)
    ax(3) = nexttile(tl);
    hold(ax(3), 'on')
    plot(ax(3), t, pos(:, 1) * 100, 'Color', 'r', 'LineWidth', 1.1, 'DisplayName', 'fwd');
    plot(ax(3), t, pos(:, 2) * 100, 'Color', 'g', 'LineWidth', 1.1, 'DisplayName', 'lat');
    plot(ax(3), t, pos(:, 3) * 100, 'Color', 'b', 'LineWidth', 1.1, 'DisplayName', 'z');
    hold(ax(3), 'off')
    ylabel(ax(3), {'Displacement (cm)', 'relative'})

    % Angular rate
    ax(4) = nexttile(tl);
    hold(ax(4), 'on')
    plot(ax(4), t, gyr(:, 1), 'Color', 'r', 'LineWidth', 1.1, 'DisplayName', '\omega_x');
    plot(ax(4), t, gyr(:, 2), 'Color', 'g', 'LineWidth', 1.1, 'DisplayName', '\omega_y');
    plot(ax(4), t, gyr(:, 3), 'Color', 'b', 'LineWidth', 1.1, 'DisplayName', '\omega_z');
    hold(ax(4), 'off')
    ylabel(ax(4), 'Angular rate (deg/s)')

    % Orientation: filter output (solid) vs logged angles (dashed)
    ax(5) = nexttile(tl);
    hold(ax(5), 'on')
    plot(ax(5), t, eul(:, 1), 'Color', 'r', 'LineWidth', 1.1, 'DisplayName', 'Roll');
    plot(ax(5), t, eul(:, 2), 'Color', 'b', 'LineWidth', 1.1, 'DisplayName', 'Pitch');
    plot(ax(5), t, angLog(:, 1), '--', 'Color', [1 0.6 0.6], 'LineWidth', 0.8, 'DisplayName', 'Roll (logged)');
    plot(ax(5), t, angLog(:, 2), '--', 'Color', [0.6 0.6 1], 'LineWidth', 0.8, 'DisplayName', 'Pitch (logged)');
    hold(ax(5), 'off')
    ylabel(ax(5), 'Angle (deg)')
    xlabel(ax(5), 'Time (s)')

    for k = 1:5
        grid(ax(k), 'on')
        box(ax(k), 'on')
        lg = legend(ax(k));
        lg.Location = 'northeastoutside';
        lg.Box = 'off';
    end
    set(ax(1:4), 'XTickLabel', [])
    linkaxes(ax, 'x')
    xlim(ax(1), [t(1) t(end)])

    if nargout > 0
        varargout{1} = fig;
    end
end

% =========================================================================
function [xyOut, theta] = alignHeading(xy, fs, winSec)
% Rotate horizontal world-frame vectors into a forward/lateral frame that
% follows the walking direction, removing gyro yaw drift and turns.
% For each sample, a sliding-window PCA on (x, y) finds the axis with the
% most motion (the swing direction); that axis becomes "forward".
%   xy     N x 2 horizontal components
%   fs     sample rate (Hz)
%   winSec window length in s; ~3-5 s (several strides)
% Returns xyOut = [fwd lat] and the heading angle theta (rad) per sample.
    x = xy(:, 1);  y = xy(:, 2);
    w  = max(3, round(winSec * fs));
    mx = movmean(x, w);   my = movmean(y, w);
    cxx = movmean(x.^2, w) - mx.^2;
    cyy = movmean(y.^2, w) - my.^2;
    cxy = movmean(x.*y, w) - mx.*my;

    phi = atan2(2*cxy, cxx - cyy);        % twice the principal-axis angle

    % Standing still: no dominant direction, so hold the last good heading
    energy = cxx + cyy;
    phi(energy < 0.05 * max(energy)) = NaN;
    if all(isnan(phi))
        phi(:) = 0;
    end
    phi = fillmissing(phi, 'previous');
    phi = fillmissing(phi, 'next');

    phi   = unwrap(phi);                  % no 180-degree flips between windows
    theta = movmean(phi, w) / 2;

    fwd =  cos(theta).*x + sin(theta).*y;
    lat = -sin(theta).*x + cos(theta).*y;
    xyOut = [fwd lat];
end

% =========================================================================
function [Q, eul] = mahony6(t, acc, gyrDeg)
% Mahony complementary filter for a 6-axis IMU.
%   acc    N x 3, g (reads +1 g on the up axis at rest)
%   gyrDeg N x 3, deg/s
% Returns quaternions Q (N x 4, body -> world, [w x y z]) and Euler angles
% [roll pitch yaw] in degrees. Yaw has no magnetometer reference, so it is
% relative to the starting heading and drifts slowly.
    Kp   = 1.0;     % accel correction strength (higher = trusts accel more)
    Ki   = 0.05;    % gyro bias learning rate
    gate = 0.3;     % skip accel correction when |a| is more than 0.3 g off 1 g

    N   = size(acc, 1);
    gyr = deg2rad(gyrDeg);
    dt  = [median(diff(t)); diff(t)];

    % Initial tilt from the first ~0.1 s of accelerometer data
    a0 = mean(acc(1:min(N, max(1, round(0.1 / median(diff(t))))), :), 1);
    r  = atan2(a0(2), a0(3));
    p  = atan2(-a0(1), hypot(a0(2), a0(3)));
    q  = [cos(r/2)*cos(p/2), sin(r/2)*cos(p/2), cos(r/2)*sin(p/2), -sin(r/2)*sin(p/2)];

    I = [0 0 0];
    Q = zeros(N, 4);
    for k = 1:N
        w = gyr(k, :);
        a = acc(k, :);
        n = norm(a);
        if abs(n - 1) < gate
            a = a / n;
            % Gravity ("up") direction in the body frame predicted by q
            v = [2*(q(2)*q(4) - q(1)*q(3)), ...
                 2*(q(1)*q(2) + q(3)*q(4)), ...
                 q(1)^2 - q(2)^2 - q(3)^2 + q(4)^2];
            e = cross(a, v);
            I = I + Ki * e * dt(k);
            w = w + Kp * e;
        end
        w = w + I;
        qd = 0.5 * quatmul(q, [0 w]);
        q  = q + qd * dt(k);
        q  = q / norm(q);
        Q(k, :) = q;
    end

    w = Q(:,1); x = Q(:,2); y = Q(:,3); z = Q(:,4);
    roll  = atan2(2*(w.*x + y.*z), 1 - 2*(x.^2 + y.^2));
    pitch = asin(max(-1, min(1, 2*(w.*y - z.*x))));
    yaw   = atan2(2*(w.*z + x.*y), 1 - 2*(y.^2 + z.^2));
    eul   = rad2deg([roll pitch yaw]);
end

function c = quatmul(a, b)
    c = [a(1)*b(1) - a(2)*b(2) - a(3)*b(3) - a(4)*b(4), ...
         a(1)*b(2) + a(2)*b(1) + a(3)*b(4) - a(4)*b(3), ...
         a(1)*b(3) - a(2)*b(4) + a(3)*b(1) + a(4)*b(2), ...
         a(1)*b(4) + a(2)*b(3) - a(3)*b(2) + a(4)*b(1)];
end

function aW = rotateToWorld(Q, a)
% Rotate body-frame vectors into the world frame, row by row.
    w = Q(:,1); x = Q(:,2); y = Q(:,3); z = Q(:,4);
    ax = a(:,1); ay = a(:,2); az = a(:,3);
    aW = [(1 - 2*(y.^2 + z.^2)).*ax + 2*(x.*y - w.*z).*ay + 2*(x.*z + w.*y).*az, ...
          2*(x.*y + w.*z).*ax + (1 - 2*(x.^2 + z.^2)).*ay + 2*(y.*z - w.*x).*az, ...
          2*(x.*z - w.*y).*ax + 2*(y.*z + w.*x).*ay + (1 - 2*(x.^2 + y.^2)).*az];
end