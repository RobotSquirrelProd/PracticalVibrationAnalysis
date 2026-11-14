% Copyright 2024 Robot Squirrel Productions.  All rights reserved. This
% computer code is proprietary to Robot Squirrel Productions and/or its
% affiliate(s) and may be covered by patents. It may not be used,
% disclosed, modified, transferred, or reproduced without prior written
% consent.
%
% ABOUT
% This test harness excercises the calculation of angle of twist from the
% torque applied to a shaft section
%
% DEVELOPMENT NOTES
% This file has been structured to run in MATLAB's unit test environment:
%   runtests CalcAngleFromTorque_Testharness
%
% Last run: 31 Oct 2024
% Totals:
%    3 Passed, 0 Failed, 0 Incomplete.
%    0.08006 seconds testing time.
% 
% The MATLAB test environment requires each section of code inside the main
% comment header to run independently. For this reason, some code pieces
% repeat.
clc

%%
% Test 1 - create a basic plot
idx_test = 1;
str_test_title = ['Test ' num2str(idx_test, '%02.0f')];

% Round values to allow for easy tracing. Reference Test case 1 in the
% companion Mathematica worksheet
d_G = 3;
d_Ip = 4;
d_L = 2;
d_T = 1;

% Call the function
d_phi = CalcAngleFromTorque(d_G, d_Ip, d_L, d_T);

% Validate the results
d_val = ( 1.0 / 6.0);
assert( abs( d_phi - d_val) < 1e-15,...
    [str_test_title ' failed to find correct angle of tiwst'])

disp ([str_test_title ' complete.'])

%%
% Housekeeping and closeout
close all
disp('All tests completed successfully')