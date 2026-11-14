%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Copyright 2026 Robot Squirrel Productions.
%
%          (\_   _/)
%          ( o   o )
%          (  ^_^  )
%             \_/_
%
% Confidential and proprietary computer code and data.
%
% All rights reserved. This computer code is proprietary to Robot Squirrel
% Productions and/or its affiliate(s) and may be covered by patents. It may
% not be used, disclosed, modified, transferred, or reproduced without
% prior written consent.
%
% ABOUT
% Sets the x-axis label, tick locations, and tick labels for a lumped
% torsional model plot so ticks land exactly at each station's axial
% location, while thinning the visible tick labels to every
% i_station_skip-th station to avoid overlapping text on models with
% many stations.
%
% EXAMPLE
% SetXTickLabels(gca, d_axial_sum, i_stat_nos, i_station_skip, b_supr_out)
%
% INPUT
% h_axes           (REQUIRED, AXES) Axes to label.
% d_axial_sum      (REQUIRED, NUMERIC VECTOR) Cumulative axial station
%                  locations. Must be monotonically increasing and have
%                  i_stat_nos elements.
% i_stat_nos       (REQUIRED, POSITIVE INTEGER) Number of stations. Must
%                  equal length(d_axial_sum).
% i_station_skip   (REQUIRED, POSITIVE INTEGER) Spacing, in stations,
%                  between visible tick labels. A value of 1 labels every
%                  station.
% b_supr_out       (REQUIRED, LOGICAL) Suppresses the console display of
%                  d_axial_sum when true.
%
% OUTPUT
% None.
%
% B. Howard
% 22 Aug 2026
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function SetXTickLabels(h_axes, d_axial_sum, i_stat_nos, i_station_skip, b_supr_out)

% Validate the input vector structure
assert(isgraphics(h_axes, 'axes'),...
    'h_axes must be a valid axes handle')
assert(length(d_axial_sum) == i_stat_nos,...
    'd_axial_sum must have i_stat_nos elements')
assert(all(diff(d_axial_sum) > 0),...
    'd_axial_sum must be monotonically increasing')

% Make h_axes current so the unqualified xlabel/xlim/gca calls below
% land on the intended panel rather than whichever axes last happened to
% be current.
axes(h_axes);

% Label the x-axis and ticks
xlabel('Station Number');
d_offset = d_axial_sum(end) * 0.05;
xlim([d_axial_sum(1)-d_offset d_axial_sum(end)+d_offset]);
if( ~b_supr_out )
    disp(d_axial_sum)
end
set(gca, 'XTick', d_axial_sum);

% Blank out every label, then reveal only every i_station_skip-th station
% number so long models don't overlap the label text.
str_x_tick_label = string(1:i_stat_nos);
str_x_tick_label(1:1:i_stat_nos) = ' ';
str_x_tick_label(i_station_skip:i_station_skip:i_stat_nos) =...
    string(i_station_skip:i_station_skip:i_stat_nos);
set(gca, 'XTickLabels', str_x_tick_label)

return
