% Copyright 2024 Robot Squirrel Productions.  All rights reserved. This
% computer code is proprietary to Robot Squirrel Productions and/or its
% affiliate(s) and may be covered by patents. It may not be used,
% disclosed, modified, transferred, or reproduced without prior written
% consent.
%
% ABOUT
% This test harness excercises the calculation of stress from the
% torque applied to a shaft section
%
% DEVELOPMENT NOTES
% This file has been structured to run in MATLAB's unit test environment:
%   runtests CalcStressFromTorque_Testharness
%
% Last run: 24 Aug 2024
% Totals:
%    4 Passed, 0 Failed, 0 Incomplete.
%    0.2928 seconds testing time.
% 
% The MATLAB test environment requires each section of code inside the main
% comment header to run independently. For this reason, some code pieces
% repeat.

%%
% Save off the script name and reset the workspace
str_script = mfilename;

clearvars
close all
clc

%%
% Test 1 - Prototype rig first calibration point
idx_test = 1;
str_test_title = ['Test ' num2str(idx_test, '%02.0f')];

% This test case evaluates the stress for the first calibration point on
% the small test rig assuming the shaft is solid.

% Inputs (lengths in units of inches):
d_ri = ( 2.75/2.0 );
d_ro = ( 3.15/2.0 );
d_force = 45;
d_dist = 56.12;
d_Tq = ( d_dist * d_force );

% Call the function to calculate the polar moment of inertia
d_Ip = CalcPolarMomentCirc(d_ro, 'd_ri', d_ri);

% Call the function to convert torque to torsional stress
taumax = CalcStressFromTorque(d_ro, d_Tq, d_Ip);

% Validate the results
d_val = 981.822997025409;
assert( abs( taumax - d_val) < 1e-12,...
    [str_test_title ' failed to find correct torsional stress'])

disp ([str_test_title ' complete.'])

%%
% Test 2 - Prototype rig hollow shaft
idx_test = 2;
str_test_title = ['Test ' num2str(idx_test, '%02.0f')];

% This test case evaluates the stress for the first calibration point on
% the small test rig assuming the shaft is hollow.

% Inputs (lengths in units of inches):
d_ri = ( 2.75/2.0 );
d_ro = ( 3.15/2.0 );
d_force = 180;
d_dist = 56.12;
d_Tq = ( d_dist * d_force );

% Call the function to calculate the polar moment of inertia
d_Ip = CalcPolarMomentCirc(d_ro, 'd_ri', d_ri);

% Call the function to convert torque to torsional stress
taumax = CalcStressFromTorque(d_ro, d_Tq, d_Ip);

% Validate the results
d_val = 3927.291988101634;
assert( abs( taumax - d_val) < 1e-12,...
    [str_test_title ' failed to find correct torsional stress'])

disp ([str_test_title ' complete.'])


%%
% Housekeeping and closeout
close all
disp('All tests completed successfully')