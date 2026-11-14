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
% Productions and/or its affiliate(s) and may be covered by patents. It
% may not be used, disclosed, modified, transferred, or reproduced without
% prior written consent.
% 
% ABOUT
% Creates the station definitions for the dynamic test rig
%
% EXAMPLE
% [d_k, cl_station_labels, d_mrsq, d_len_station] = ...
%       TEST_KIT_LUMPED_PARAMS_SMALLER_ROTOR()
%
% INPUTS
%
% OUTPUTS
%   d_k (REQUIRED, NUMERIC VECTOR) - station-to-station torsional stiffness values.
%   cl_station_labels (REQUIRED, CELL ARRAY) - Station description labels.
%   d_mrsq (REQUIRED, NUMERIC VECTOR) - Polar mass moments of inertia 
%     distributed to stations.
%   d_len_station (REQUIRED, NUMERIC VECTOR) - station lengths in meters.
%
% NOTES
%   - Stiffness terms are assembled using degree-to-radian conversion.
%   - A leading zero is prepended to d_len_station for indexing alignment.
%
% B. Howard
% July 2026
%
function [d_k, cl_station_labels, d_mrsq,d_len_station] =...
    Test_Kit_Lumped_Params_Smaller_Rotor()

%%
% Define the torsional stiffness for each station

% Define the conversion factor from degrees to radians
d_ang_2rad = deg2rad(1);

% This shaft segment shows up a few times
d_station03_shaft_01 = ( 237.07 / d_ang_2rad );
d_station05_shaft_stress_03 = 578.28/d_ang_2rad;

% McMaster-Carr coupling properties
d_rigid_coupling = ( 36227.0 / d_ang_2rad );

% Torque tube properties
d_torque_tube = ( 168.1 / d_ang_2rad );

% Define station stiffness properties
d_k = [];
d_k(1) = ( 157.69 / d_ang_2rad );
d_k(2) = ( 2299.4 / d_ang_2rad );
d_k(3) = ( 298.49 / d_ang_2rad );
d_k(4) = ( 1.0762e5 / d_ang_2rad );
d_k(5) = ( 2202.6/d_ang_2rad );
d_k(6) = d_station05_shaft_stress_03;
d_k(7) = ( 569.55 / d_ang_2rad );
d_k(8) = ( 578.28 / d_ang_2rad );
d_k(9) = ( 304.78 / d_ang_2rad );
d_k(10) = d_rigid_coupling;
d_k(11) = d_torque_tube;
d_k(12) = d_rigid_coupling;
d_k(13) = d_station03_shaft_01;
d_k(14) = (1.0794e5 / d_ang_2rad);
d_k(15) = d_station03_shaft_01;
d_k(16) = d_rigid_coupling;
d_k(17) = d_torque_tube;
d_k(18) = d_rigid_coupling;
d_k(19) = d_station03_shaft_01;
d_k(20) = (1.0778e5 / d_ang_2rad );
d_k(21) = ( 354.94 / d_ang_2rad );

clear d_ang_2rad d_station03_shaft_01 d_station05_shaft_stress_03
clear d_rigid_coupling d_torque_tube

%%
% Define station names

cl_station_labels{1} = 'Drive Motor';
cl_station_labels{2} = 'Drive Motor Coupling';
cl_station_labels{3} = 'Shaft Segment 01';
cl_station_labels{4} = 'Shaft Segment 02';
cl_station_labels{5} = 'Shaft Segment 03';
cl_station_labels{6} = 'Shaft Stress Diameter 01';
cl_station_labels{7} = 'Shaft Stress Diameter 02';
cl_station_labels{8} = 'Shaft Stress Diameter 03';
cl_station_labels{9} = 'Shaft Segment 04';
cl_station_labels{10} = 'Coupling';
cl_station_labels{11} = 'Torque Tube';
cl_station_labels{12} = 'Coupling';
cl_station_labels{13} = 'Shaft Segment 05';
cl_station_labels{14} = 'Shaft Segment 06';
cl_station_labels{15} = 'Shaft Segment 07';
cl_station_labels{16} = 'Coupling';
cl_station_labels{17} = 'Torque Tube';
cl_station_labels{18} = 'Coupling';
cl_station_labels{19} = 'Shaft Segment 08';
cl_station_labels{20} = 'Shaft Segment 09';
cl_station_labels{21} = 'Shaft Segment 10';

%%
% Polar mass moment of inertia

% Define common motor polar mass moment of inertia values
d_mrsq_motor = 1.165e-3;
d_mrsq_flex_coup = 4.3499e-5;

d_mrsq_shaft_seg_01 = 2.6212e-5;
d_mrsq_shaft_seg_02 = 1.5818e-5;

d_mrsq_stress_dia_01 = 4.3519e-8;
d_mrsq_stress_dia_02 = 4.2958e-8;
d_mrsq_stress_dia_03 = 4.3519e-8;

d_mrsq_shaft_seg_03 = 9.1795e-6;
d_mrsq_shaft_seg_04 = 1.9696e-5;
d_mrsq_shaft_seg_05 = 1.4751e-5;

d_mrsq_rigid_coupling = 2.0131e-5;
d_mrsq_torque_tube = .0001221;

d_mrsq_shaft_seg_06 = 0.0090473;
d_mrsq_shaft_seg_07 = 0.0047983;
d_mrsq_shaft_seg_08 = 0.0047983;


% Distribute the moi to the station numbers
d_mrsq = [];
d_mrsq(1) = ( 0.5 * d_mrsq_motor );
d_mrsq(2) = (...
    ( 0.5 * d_mrsq_motor) +...
    ( 0.5 * d_mrsq_flex_coup)...
    );
d_mrsq(3) = (...
    ( 0.5 * d_mrsq_flex_coup ) +...
    ( 0.5 * d_mrsq_shaft_seg_04 )...
    );
d_mrsq(4) = 0.5*d_mrsq_shaft_seg_04 + 0.5*d_mrsq_shaft_seg_06;
d_mrsq(5) = 0.5*d_mrsq_shaft_seg_06 + 0.5*d_mrsq_shaft_seg_02;
d_mrsq(6) = 0.5*d_mrsq_shaft_seg_02 + 0.5*d_mrsq_stress_dia_01;
d_mrsq(7) = 0.5*d_mrsq_stress_dia_01 + 0.5*d_mrsq_stress_dia_02;
d_mrsq(8) = 0.5*d_mrsq_stress_dia_02 + 0.5*d_mrsq_stress_dia_03;
d_mrsq(9) = 0.5*d_mrsq_stress_dia_03 + 0.5*d_mrsq_shaft_seg_03;
d_mrsq(10) = 0.5*d_mrsq_shaft_seg_03 + 0.5*d_mrsq_rigid_coupling;
d_mrsq(11) = 0.5*d_mrsq_rigid_coupling + 0.5*d_mrsq_torque_tube;
d_mrsq(12) = 0.5*d_mrsq_torque_tube + 0.5*d_mrsq_rigid_coupling;
d_mrsq(13) = 0.5*d_mrsq_rigid_coupling + 0.5*d_mrsq_shaft_seg_01;
d_mrsq(14) = 0.5*d_mrsq_shaft_seg_01 + 0.5*d_mrsq_shaft_seg_07;
d_mrsq(15) = 0.5*d_mrsq_shaft_seg_07 + 0.5*d_mrsq_shaft_seg_01;
d_mrsq(16) = 0.5*d_mrsq_shaft_seg_01 + 0.5*d_mrsq_rigid_coupling;
d_mrsq(17) = 0.5*d_mrsq_rigid_coupling + 0.5*d_mrsq_torque_tube;
d_mrsq(18) = 0.5*d_mrsq_torque_tube + 0.5*d_mrsq_rigid_coupling;
d_mrsq(19) = 0.5*d_mrsq_rigid_coupling + 0.5*d_mrsq_shaft_seg_01;
d_mrsq(20) = 0.5*d_mrsq_shaft_seg_01 + 0.5*d_mrsq_shaft_seg_08;
d_mrsq(21) = 0.5*d_mrsq_shaft_seg_08 + 0.5*d_mrsq_shaft_seg_05;
d_mrsq(22) = 0.5*d_mrsq_shaft_seg_05+.00001545;

clear d_mrsq_motor d_mrsq_flex_coup d_mrsq_shaft_seg_01
clear d_mrsq_shaft_seg_02 d_mrsq_stress_dia_01 d_mrsq_stress_dia_02
clear d_mrsq_stress_dia_03 d_mrsq_shaft_seg_03 d_mrsq_shaft_seg_04
clear d_mrsq_shaft_seg_05 d_mrsq_rigid_coupling d_mrsq_torque_tube
clear d_mrsq_shaft_seg_06 d_mrsq_shaft_seg_07 d_mrsq_shaft_seg_08

%% 
% Define station lengths in units of meters

d_len_shaft_01 =  0.0839216;
d_len_stress_dia_01 = ( ( 0.42 * 0.0254 ) / 3.0 );
d_len_coup = 0.00762;
d_len_torque_tube = 0.16519652;
d_len_shaft_02 = ( 0.25*.0254 );

% Assign the lengths to the station numbers
d_len_station = [];
d_len_station(1) = ( 0.27686 / 2.0 );
d_len_station(2) = 0.03090418;
d_len_station(3) = 0.05334;
d_len_station(4) = d_len_shaft_02;
d_len_station(5) = 0.0127;
d_len_station(6) = d_len_stress_dia_01;
d_len_station(7) = d_len_stress_dia_01;
d_len_station(8) = d_len_stress_dia_01;
d_len_station(9) = 0.0605536;
d_len_station(10) = d_len_coup;
d_len_station(11) = d_len_torque_tube;
d_len_station(12) = d_len_coup;
d_len_station(13) = d_len_shaft_01;
d_len_station(14) = d_len_shaft_02;
d_len_station(15) = d_len_shaft_01;
d_len_station(16) = d_len_coup;
d_len_station(17) = d_len_torque_tube;
d_len_station(18) = d_len_coup;
d_len_station(19) = d_len_shaft_01;
d_len_station(20) = d_len_shaft_02;
d_len_station(21) = 0.028575;


d_len_station=[0 d_len_station];

clear d_len_shaft_01 d_len_stress_dia_01

return

