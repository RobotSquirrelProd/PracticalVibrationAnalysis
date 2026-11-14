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
% This test harness exercises the system-matrix off-diagonal
% visualization function (VisSystemMatrices).
%
% DEVELOPMENT NOTES
% This file has been structured to run in MATLAB's unit test environment:
%   results = runtests("VisSystemMatrices_Tests.m");
%   table(results)
%
classdef VisSystemMatrices_Tests < matlab.unittest.TestCase

    properties (Constant, Access = private)
        d_abs_tol = 1e-9
    end

    methods (TestMethodTeardown)

        function closeFigures(~)
            close all
        end

    end

    methods (Test)

        function testExtractsStiffnessAndDampingFromKnownSystem(testCase)
            % Build A directly from a known 3-station tridiagonal K/C
            % (mirroring CalcForcedTorsResp's FormA-style assembly) and
            % confirm the recovered matrices match the true (un-
            % normalized) K and C exactly, not the mass-normalized
            % M^-1*K / M^-1*C sub-blocks actually stored in A.

            d_MoIp = [1, 2, 3];
            d_kt = [500, 2000, 0];
            d_damp_int = [1.5, 3.2, 0];

            d_K = [...
                d_kt(1), -d_kt(1), 0;...
                -d_kt(1), (d_kt(1) + d_kt(2)), -d_kt(2);...
                0, -d_kt(2), d_kt(2)];
            d_C = [...
                d_damp_int(1), -d_damp_int(1), 0;...
                -d_damp_int(1), (d_damp_int(1) + d_damp_int(2)), -d_damp_int(2);...
                0, -d_damp_int(2), d_damp_int(2)];
            d_M_inv = diag(1 ./ d_MoIp);

            d_A = [zeros(3), eye(3); -d_M_inv*d_K, -d_M_inv*d_C];

            [~, d_mat_stiff, d_mat_damp] = VisSystemMatrices(...
                d_A, d_MoIp, 'b_no_plots', true);

            testCase.verifyEqual(d_mat_stiff, d_K,...
                "AbsTol", testCase.d_abs_tol,...
                "Failed to recover the true (un-normalized) stiffness matrix.")
            testCase.verifyEqual(d_mat_damp, d_C,...
                "AbsTol", testCase.d_abs_tol,...
                "Failed to recover the true (un-normalized) damping matrix.")
        end

        function testNoPlotsSkipsFigureCreation(testCase)

            d_A = [zeros(2), eye(2); -eye(2), -eye(2)];
            d_MoIp = [1, 1];

            [h_fig, ~, ~] = VisSystemMatrices(d_A, d_MoIp, 'b_no_plots', true);

            testCase.verifyEmpty(h_fig,...
                "b_no_plots=true must skip figure creation.")
        end

        function testPlotsCreateTwoPanelFigure(testCase)

            d_A = [zeros(2), eye(2); -eye(2), -eye(2)];
            d_MoIp = [1, 1];

            [h_fig, ~, ~] = VisSystemMatrices(d_A, d_MoIp);

            testCase.verifyNotEmpty(h_fig,...
                "Failed to create a figure when b_no_plots is false.")
            h_axes = findobj(h_fig, 'Type', 'axes');
            testCase.verifyEqual(numel(h_axes), 2,...
                "Expected exactly 2 subplot axes (stiffness, damping).")
        end

        function testOddSizedMatrixErrors(testCase)

            d_A_odd = zeros(3);
            d_MoIp = [1, 1];

            testCase.verifyError(...
                @() VisSystemMatrices(d_A_odd, d_MoIp),...
                ?MException,...
                "An odd-sized (non-block) A matrix did not error.")
        end

        function testNonSquareMatrixErrors(testCase)

            d_A_non_square = zeros(2, 4);
            d_MoIp = [1, 1];

            testCase.verifyError(...
                @() VisSystemMatrices(d_A_non_square, d_MoIp),...
                ?MException,...
                "A non-square A matrix did not error.")
        end

        function testMismatchedMoIpLengthErrors(testCase)

            d_A = [zeros(2), eye(2); -eye(2), -eye(2)];
            d_MoIp_wrong_len = [1, 1, 1];

            testCase.verifyError(...
                @() VisSystemMatrices(d_A, d_MoIp_wrong_len),...
                "VisSystemMatrices:MismatchedMoIpLength",...
                "A d_MoIp length mismatched to d_A did not error.")
        end

        function testNonZeroTopLeftBlockErrors(testCase)
            % The top-left block of A must be all zero for the
            % established state-space form; corrupt it and confirm the
            % sanity check catches it.

            d_A = [zeros(2), eye(2); -eye(2), -eye(2)];
            d_A(1, 1) = 5;
            d_MoIp = [1, 1];

            testCase.verifyError(...
                @() VisSystemMatrices(d_A, d_MoIp),...
                "VisSystemMatrices:UnexpectedTopLeftBlock",...
                "A non-zero top-left block did not error.")
        end

        function testNonIdentityTopRightBlockErrors(testCase)
            % The top-right block of A must be the identity matrix for
            % the established state-space form; corrupt it and confirm
            % the sanity check catches it.

            d_A = [zeros(2), eye(2); -eye(2), -eye(2)];
            d_A(1, 3) = 0.5;
            d_MoIp = [1, 1];

            testCase.verifyError(...
                @() VisSystemMatrices(d_A, d_MoIp),...
                "VisSystemMatrices:UnexpectedTopRightBlock",...
                "A non-identity top-right block did not error.")
        end

        function testSymmetricMatricesReportZeroAsymmetryInTitle(testCase)
            % A physically valid (symmetric) K/C pair must report ~0
            % asymmetry in both panel titles.

            d_MoIp = [1, 2, 3];
            d_kt = [500, 2000, 0];
            d_damp_int = [1.5, 3.2, 0];

            d_K = [...
                d_kt(1), -d_kt(1), 0;...
                -d_kt(1), (d_kt(1) + d_kt(2)), -d_kt(2);...
                0, -d_kt(2), d_kt(2)];
            d_C = [...
                d_damp_int(1), -d_damp_int(1), 0;...
                -d_damp_int(1), (d_damp_int(1) + d_damp_int(2)),...
                -d_damp_int(2);...
                0, -d_damp_int(2), d_damp_int(2)];
            d_M_inv = diag(1 ./ d_MoIp);

            d_A = [zeros(3), eye(3); -d_M_inv*d_K, -d_M_inv*d_C];

            [h_fig, ~, ~] = VisSystemMatrices(d_A, d_MoIp);

            h_axes = findobj(h_fig, 'Type', 'axes');
            for idx = 1:numel(h_axes)
                d_asymmetry = testCase.localExtractAsymmetry(...
                    h_axes(idx).Title.String);
                testCase.verifyEqual(d_asymmetry, 0, "AbsTol", 1e-9,...
                    "Symmetric matrix panel did not report ~0 " +...
                    "asymmetry in its title.")
            end
        end

        function testAsymmetricMatrixReportsNonzeroAsymmetry(testCase)
            % A deliberately corrupted (asymmetric) K must report a
            % nonzero asymmetry in its panel title, matching an
            % independent recomputation from the returned d_mat_stiff.

            d_MoIp = [1, 2, 3];
            d_kt = [500, 2000, 0];
            d_damp_int = [1.5, 3.2, 0];

            d_K = [...
                d_kt(1), -d_kt(1), 0;...
                -d_kt(1), (d_kt(1) + d_kt(2)), -d_kt(2);...
                0, -d_kt(2), d_kt(2)];
            d_K(1, 2) = (d_K(1, 2) + 10);
            d_C = [...
                d_damp_int(1), -d_damp_int(1), 0;...
                -d_damp_int(1), (d_damp_int(1) + d_damp_int(2)),...
                -d_damp_int(2);...
                0, -d_damp_int(2), d_damp_int(2)];
            d_M_inv = diag(1 ./ d_MoIp);

            d_A = [zeros(3), eye(3); -d_M_inv*d_K, -d_M_inv*d_C];

            [h_fig, d_mat_stiff, ~] = VisSystemMatrices(d_A, d_MoIp);

            d_asymmetry_expected = (norm(d_mat_stiff - d_mat_stiff.',...
                'fro') / norm(d_mat_stiff, 'fro'));

            h_axes = findobj(h_fig, 'Type', 'axes');
            b_found = false;
            for idx = 1:numel(h_axes)
                if strcmp(h_axes(idx).ZLabel.String, 'K')
                    b_found = true;
                    d_asymmetry = testCase.localExtractAsymmetry(...
                        h_axes(idx).Title.String);
                    testCase.verifyGreaterThan(d_asymmetry, 0,...
                        "Asymmetric stiffness matrix panel reported " +...
                        "0 asymmetry.")
                    testCase.verifyEqual(d_asymmetry,...
                        d_asymmetry_expected, "RelTol", 1e-2,...
                        "Title asymmetry did not match an " +...
                        "independent recomputation.")
                end
            end
            testCase.verifyTrue(b_found,...
                "Failed to locate the stiffness matrix panel (ZLabel K).")
        end

    end

    methods (Access = private)

        function d_asymmetry = localExtractAsymmetry(~, str_title)
            cl_tokens = regexp(str_title,...
                'asymmetry = ([0-9.eE+-]+)', 'tokens');
            d_asymmetry = str2double(cl_tokens{1}{1});
        end

    end

end
