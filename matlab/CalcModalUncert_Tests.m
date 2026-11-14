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
% This test harness exercises the worst-case-perturbation mode shape
% uncertainty scan (CalcModalUncert).
%
% DEVELOPMENT NOTES
% This file has been structured to run in MATLAB's unit test environment:
%   results = runtests("CalcModalUncert_Tests.m");
%   table(results)
%
classdef CalcModalUncert_Tests < matlab.unittest.TestCase

    properties (Constant, Access = private)
        d_abs_tol = 1e-12
    end

    methods (Test)

        function testIdenticalPerturbationsGiveZeroUncertainty(testCase)
            % Every perturbation step matches the nominal mode shape
            % exactly (MAC = 1.0 throughout), so no perturbation ever
            % beats the ideal-match starting value and the uncertainty
            % must stay all zero.

            d_eigvec = [1.0, 0.2; 0.6, -0.5; 0.3, 0.8; -0.1, 0.4];
            d_ft_cpm = [200, 400];
            n_pert_steps = 3;
            d_mat_eig_sorted_delR = repmat(...
                reshape(d_eigvec, [1, 4, 2]), [n_pert_steps, 1, 1]);
            i_mac_window_len = 5;

            d_u_eigvec = CalcModalUncert(...
                d_eigvec, d_ft_cpm, d_mat_eig_sorted_delR, i_mac_window_len);

            testCase.verifyEqual(d_u_eigvec, zeros(size(d_eigvec)),...
                "AbsTol", testCase.d_abs_tol,...
                "Identical perturbations must produce zero uncertainty.")
        end

        function testSelectsWorstCaseOrthogonalPerturbation(testCase)
            % A window longer than the mode shape falls back to a
            % single whole-segment MAC (calcPiecewiseMAC's documented
            % short-segment behavior), making the expected MAC values
            % easy to hand-verify: an identical perturbation scores
            % MAC = 1.0 (never beats the ideal-match start value), while
            % an orthogonal perturbation scores MAC = 0.0 (the worst
            % possible score) and must be the one kept.

            d_y = [1; 0];
            d_y_pert_identical = d_y;
            d_y_pert_orthogonal = [0; 1];

            d_eigvec = d_y;
            d_ft_cpm = 200;
            d_mat_eig_sorted_delR = reshape(...
                [d_y_pert_identical, d_y_pert_orthogonal]', [2, 2, 1]);
            i_mac_window_len = 5;

            d_u_eigvec = CalcModalUncert(...
                d_eigvec, d_ft_cpm, d_mat_eig_sorted_delR, i_mac_window_len);

            d_u_expected = abs(abs(d_y) - abs(d_y_pert_orthogonal));
            testCase.verifyEqual(d_u_eigvec, d_u_expected,...
                "AbsTol", testCase.d_abs_tol,...
                "Failed to select the worst-case (lowest-MAC) " +...
                "perturbation.")
        end

        function testModesAreScannedIndependently(testCase)
            % Two modes with unrelated worst-case perturbations must
            % each land in their own output column, unaffected by the
            % other mode's perturbation set.

            d_eigvec = [1, 0; 0, 1];
            d_ft_cpm = [200, 400];
            i_mac_window_len = 5;

            % Mode 1: worst case is orthogonal to [1;0].
            d_pert_mode1 = [1, 0; 0, 1];
            % Mode 2: worst case is orthogonal to [0;1].
            d_pert_mode2 = [0, 1; 1, 0];

            d_mat_eig_sorted_delR = zeros(2, 2, 2);
            d_mat_eig_sorted_delR(:,:,1) = d_pert_mode1;
            d_mat_eig_sorted_delR(:,:,2) = d_pert_mode2;

            d_u_eigvec = CalcModalUncert(...
                d_eigvec, d_ft_cpm, d_mat_eig_sorted_delR, i_mac_window_len);

            d_u_expected = [1, 1; 1, 1];
            testCase.verifyEqual(d_u_eigvec, d_u_expected,...
                "AbsTol", testCase.d_abs_tol,...
                "Each mode's worst-case perturbation must be tracked " +...
                "independently.")
        end

        function testExtraEigvecColumnsBeyondModesStayZero(testCase)
            % d_eigvec may carry more columns than the number of
            % targeted modes (e.g. a retained rigid-body column); only
            % the first numel(d_ft_cpm) columns are scanned, so any
            % trailing column must be left at zero.

            d_eigvec = [1, 0, 5; 0, 1, 6];
            d_ft_cpm = 200;
            d_mat_eig_sorted_delR = reshape([0; 1], [1, 2, 1]);
            i_mac_window_len = 5;

            d_u_eigvec = CalcModalUncert(...
                d_eigvec, d_ft_cpm, d_mat_eig_sorted_delR, i_mac_window_len);

            testCase.verifySize(d_u_eigvec, size(d_eigvec),...
                "Output must match the full size of d_eigvec.")
            testCase.verifyEqual(d_u_eigvec(:, 2:3), zeros(2, 2),...
                "AbsTol", testCase.d_abs_tol,...
                "Columns beyond the targeted modes must stay zero.")
        end

        function testMatchesBruteForceWorstCaseScan(testCase)
            % Independently re-derive the expected worst-case
            % uncertainty (via direct calcPiecewiseMAC calls) for a
            % larger, more realistic multi-mode / multi-step sweep, and
            % compare against CalcModalUncert's result.

            d_eigvec = [1.0, 0.2; 0.6, -0.5; 0.3, 0.8; -0.1, 0.4];
            d_ft_cpm = [200, 400];
            i_mac_window_len = 3;

            d_mat_eig_sorted_delR = zeros(4, 4, 2);
            d_mat_eig_sorted_delR(:,:,1) = [...
                1.0, 0.6, 0.3, -0.1;...
                0.9, 0.5, 0.35, -0.05;...
                0.2, 0.9, -0.3, 0.6;...
                0.95, 0.55, 0.28, -0.12];
            d_mat_eig_sorted_delR(:,:,2) = [...
                0.2, -0.5, 0.8, 0.4;...
                0.25, -0.45, 0.75, 0.42;...
                0.19, -0.52, 0.81, 0.39;...
                -0.4, 0.3, -0.1, 0.9];

            d_u_eigvec = CalcModalUncert(...
                d_eigvec, d_ft_cpm, d_mat_eig_sorted_delR, i_mac_window_len);

            d_u_expected = CalcModalUncert_Tests.calcWorstCaseUncertBruteForce(...
                d_eigvec, d_mat_eig_sorted_delR, i_mac_window_len);

            testCase.verifyEqual(d_u_eigvec, d_u_expected,...
                "AbsTol", testCase.d_abs_tol,...
                "Failed to match an independently re-derived " +...
                "brute-force worst-case scan.")
        end

        function testNonNumericEigvecErrors(testCase)

            testCase.verifyError(...
                @() CalcModalUncert(...
                    {1, 2}, 200, zeros(1, 2, 1), 5),...
                ?MException,...
                "A non-numeric d_eigvec did not error.")

        end

        function testNonPositiveWindowLenErrors(testCase)

            d_eigvec = [1; 0];
            d_ft_cpm = 200;
            d_mat_eig_sorted_delR = reshape([1; 0], [1, 2, 1]);

            testCase.verifyError(...
                @() CalcModalUncert(...
                    d_eigvec, d_ft_cpm, d_mat_eig_sorted_delR, 0),...
                ?MException,...
                "A non-positive i_mac_window_len did not error.")

        end

    end

    methods (Static, Access = private)

        function d_u_eigvec = calcWorstCaseUncertBruteForce(...
                d_eigvec, d_mat_eig_sorted_delR, i_mac_window_len)

            n_modes = size(d_mat_eig_sorted_delR, 3);
            n_pert_steps = size(d_mat_eig_sorted_delR, 1);
            d_u_eigvec = zeros(size(d_eigvec));

            for idx_mode = 1:n_modes

                d_mac_final = 1.0;
                d_y = d_eigvec(:, idx_mode);

                for idx_pert = 1:n_pert_steps

                    d_y_pert = d_mat_eig_sorted_delR(idx_pert,:,idx_mode)';
                    d_mac = calcPiecewiseMAC(d_y, d_y_pert, i_mac_window_len);

                    if( d_mac < d_mac_final )
                        d_mac_final = d_mac;
                        d_u_eigvec(:, idx_mode) = ...
                            abs( abs(d_y) - abs(d_y_pert) );
                    end

                end

            end

        end

    end

end
