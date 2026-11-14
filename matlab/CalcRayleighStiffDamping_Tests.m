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
% Copyright 2026 Robot Squirrel Productions.  All rights reserved. This
% computer code is proprietary to Robot Squirrel Productions and/or its
% affiliate(s) and may be covered by patents. It may not be used,
% disclosed, modified, transferred, or reproduced without prior written
% consent.
%
% ABOUT
% This test harness exercises the stiffness-proportional (Rayleigh)
% internal damping calculation.
%
% DEVELOPMENT NOTES
% This file has been structured to run in MATLAB's unit test environment:
%   results = runtests("CalcRayleighStiffDamping_Tests.m");
%   table(results)
%
classdef CalcRayleighStiffDamping_Tests < matlab.unittest.TestCase

    properties (Constant, Access = private)
        d_rel_tol = 1e-9
        d_abs_tol = 1e-15
    end

    methods (Test)
        function testDefaultTargetsFirstMode(testCase)
            % Two-station system, three-element padded stiffness vector.
            % Default i_mode should target d_ft_cpm(1).

            d_tors_stiff = [100, 200, 0];
            d_ft_cpm = [600, 1200];
            d_damping_ratio = 0.05;

            [d_damp_int, d_beta] = CalcRayleighStiffDamping(...
                d_tors_stiff, d_ft_cpm, d_damping_ratio);

            d_beta_expected = 0.0015915494309189535;
            d_damp_int_expected = [0.15915494309189535, ...
                0.318309886183790671, 0];

            testCase.verifyEqual(d_beta, d_beta_expected, ...
                "RelTol", testCase.d_rel_tol, ...
                "Default call returned the wrong beta coefficient.");
            testCase.verifyEqual(d_damp_int, d_damp_int_expected, ...
                "RelTol", testCase.d_rel_tol, ...
                "Default call returned the wrong damping vector.");
        end

        function testExplicitFirstModeMatchesDefault(testCase)
            % Passing 'i_mode', 1 explicitly must match the default call.

            d_tors_stiff = [100, 200, 0];
            d_ft_cpm = [600, 1200];
            d_damping_ratio = 0.05;

            d_damp_int_default = CalcRayleighStiffDamping(...
                d_tors_stiff, d_ft_cpm, d_damping_ratio);
            d_damp_int_explicit = CalcRayleighStiffDamping(...
                d_tors_stiff, d_ft_cpm, d_damping_ratio, 'i_mode', 1);

            testCase.verifyEqual(d_damp_int_explicit, d_damp_int_default, ...
                "AbsTol", testCase.d_abs_tol, ...
                "Explicit i_mode=1 did not match the default call.");
        end

        function testTargetsSecondMode(testCase)
            % Targeting the second natural frequency should use
            % d_ft_cpm(2) instead of d_ft_cpm(1).

            d_tors_stiff = [100, 200, 0];
            d_ft_cpm = [600, 1200];
            d_damping_ratio = 0.08;

            [d_damp_int, d_beta] = CalcRayleighStiffDamping(...
                d_tors_stiff, d_ft_cpm, d_damping_ratio, 'i_mode', 2);

            d_beta_expected = 0.0012732395447351627;
            d_damp_int_expected = [0.12732395447351627, ...
                0.254647908947032537, 0];

            testCase.verifyEqual(d_beta, d_beta_expected, ...
                "RelTol", testCase.d_rel_tol, ...
                "i_mode=2 returned the wrong beta coefficient.");
            testCase.verifyEqual(d_damp_int, d_damp_int_expected, ...
                "RelTol", testCase.d_rel_tol, ...
                "i_mode=2 returned the wrong damping vector.");
        end

        function testZeroDampingRatioGivesZeroDamping(testCase)
            % A target damping ratio of zero must produce an all-zero
            % damping vector regardless of stiffness or frequency.

            d_tors_stiff = [500, 300, 0];
            d_ft_cpm = 900;
            d_damping_ratio = 0;

            [d_damp_int, d_beta] = CalcRayleighStiffDamping(...
                d_tors_stiff, d_ft_cpm, d_damping_ratio);

            testCase.verifyEqual(d_beta, 0, ...
                "AbsTol", testCase.d_abs_tol, ...
                "Zero damping ratio did not yield beta = 0.");
            testCase.verifyEqual(d_damp_int, [0, 0, 0], ...
                "AbsTol", testCase.d_abs_tol, ...
                "Zero damping ratio did not yield an all-zero vector.");
        end

        function testPaddedTrailingZeroIsPreserved(testCase)
            % The convention of a trailing zero-padded stiffness element
            % must carry through to the output damping vector.

            d_tors_stiff = [100, 200, 300, 0];
            d_ft_cpm = [400, 800, 1200];
            d_damping_ratio = 0.03;

            d_damp_int = CalcRayleighStiffDamping(...
                d_tors_stiff, d_ft_cpm, d_damping_ratio);

            testCase.verifyEqual(d_damp_int(end), 0, ...
                "AbsTol", testCase.d_abs_tol, ...
                "Trailing zero-padded stiffness element was not preserved.");
        end

        function testInvalidModeIndexErrors(testCase)
            % Requesting a mode beyond the length of d_ft_cpm must error.

            d_tors_stiff = [100, 200, 0];
            d_ft_cpm = [600, 1200];
            d_damping_ratio = 0.05;

            testCase.verifyError(@() CalcRayleighStiffDamping(...
                d_tors_stiff, d_ft_cpm, d_damping_ratio, 'i_mode', 3), ...
                ?MException, ...
                "i_mode beyond the length of d_ft_cpm did not error.");
        end

        function testNegativeDampingRatioErrors(testCase)
            % A negative damping ratio is not physically valid input.

            d_tors_stiff = [100, 200, 0];
            d_ft_cpm = [600, 1200];
            d_damping_ratio = -0.01;

            testCase.verifyError(@() CalcRayleighStiffDamping(...
                d_tors_stiff, d_ft_cpm, d_damping_ratio), ...
                ?MException, ...
                "A negative damping ratio did not error.");
        end
    end
end
