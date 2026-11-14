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
% This file exercises CalcTorqueFromStress.
% Verification values are taken from the companion Mathematica worksheet
% "CalcTorqueFromStress.nb".
%
% Run with:
%   results = runtests("CalcTorqueFromStress_Tests.m"); table(results)
%
% Last run: (not yet run)
%

classdef CalcTorqueFromStress_Tests < matlab.unittest.TestCase

    properties (Constant, Access = private)
        % Absolute tolerance used for all numerical comparisons.
        % Values were verified against the Mathematica worksheet.
        d_abs_tol = 1e-10
    end

    methods (TestMethodTeardown)
        function closeFigures(~)
            close all
        end
    end

    methods (Test)

        % ------------------------------------------------------------------
        % Test 01 - USCS units. Hollow shaft, stress in psi, torque in lbf-in.
        % Geometry and expected values verified in CalcTorqueFromStress.nb.
        % ------------------------------------------------------------------
        function testUscsHollowShaft(testCase)
            inn_dia = 3.3125;
            out_dia = 4.1250;
            tau_max = 30000;

            [d_tq, j_polar] = CalcTorqueFromStress(out_dia, inn_dia, tau_max);

            testCase.verifyEqual(j_polar, 16.60452560354039, ...
                'AbsTol', testCase.d_abs_tol, ...
                'j_polar does not match Mathematica reference (USCS).')

            testCase.verifyEqual(d_tq, 241520.372415133, ...
                'AbsTol', testCase.d_abs_tol, ...
                'd_tq does not match Mathematica reference (USCS).')
        end

        % ------------------------------------------------------------------
        % Test 02 - SI units. Solid shaft (zero inner diameter),
        % stress in pascals, torque in newton-meters.
        % ------------------------------------------------------------------
        function testSiSolidShaft(testCase)
            inn_dia = 0;
            out_dia = 2.5 / 1000;
            tau_max = 1000000;

            [d_tq, ~] = CalcTorqueFromStress(out_dia, inn_dia, tau_max);

            testCase.verifyEqual(d_tq, 0.003067961575771283, ...
                'AbsTol', testCase.d_abs_tol, ...
                'd_tq does not match Mathematica reference (SI).')
        end

    end

end
