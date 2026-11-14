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
% This test harness exercises the modal-target internal damping
% back-solve (CalcTorsDampFromModal).
%
% DEVELOPMENT NOTES
% This file has been structured to run in MATLAB's unit test environment:
%   results = runtests("CalcTorsDampFromModal_Tests.m");
%   table(results)
%
classdef CalcTorsDampFromModal_Tests < matlab.unittest.TestCase

    properties (Constant, Access = private)
        d_rel_tol = 1e-9
        d_abs_tol = 1e-12
    end

    methods (Test)

        function testSquareSystemReproducesTargetZeta(testCase)
            % A 3-station / 2-mode system is exactly determined (2
            % elements, 2 modes): the back-solved d_damp_int must, when
            % fed back through the modal formula, reproduce the
            % requested damping ratios to numerical precision.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.011];

            % Orthonormal-ish (not mass-normalized) mode shapes, chosen
            % arbitrarily but distinct/independent so A_c is invertible.
            d_eigvec = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5];

            [d_damp_int, d_J_modal, d_b_c] = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r);

            % Recompute modal damping coefficients from the solved
            % element damping vector (excluding the trailing pad) and
            % compare against d_b_c / the requested zeta.
            d_J_mat = diag(d_MoIp);
            d_omega_n = (2 * pi * (d_ft_cpm / 60.0));
            for idx_mode = 1:2
                d_phi = d_eigvec(:, idx_mode);
                d_J_modal_expected = (d_phi' * d_J_mat * d_phi);
                d_A_row = (diff(d_phi).^2).';
                d_b_recomputed = (d_A_row * d_damp_int(1:end-1).');
                d_zeta_recomputed = d_b_recomputed /...
                    (2 * d_omega_n(idx_mode) * d_J_modal_expected);

                testCase.verifyEqual(d_J_modal(idx_mode),...
                    d_J_modal_expected, "RelTol", testCase.d_rel_tol,...
                    "Modal inertia did not match the expected value.")
                testCase.verifyEqual(d_zeta_recomputed,...
                    d_zeta_r(idx_mode), "RelTol", testCase.d_rel_tol,...
                    "Solved damping vector did not reproduce the " +...
                    "requested modal damping ratio.")
            end

            testCase.verifyEqual(numel(d_b_c), 2,...
                "d_b_c did not have one entry per targeted mode.")
        end

        function testZetaFitAndResidualForSquareSystem(testCase)
            % For the same exactly-determined system, d_zeta_fit must
            % reproduce d_zeta_r to numerical precision, making
            % struct_diag.d_zeta_residual ~0.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.011];
            d_eigvec = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5];

            [~, ~, ~, ~, d_zeta_fit, struct_diag] = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r);

            testCase.verifyEqual(d_zeta_fit, d_zeta_r(:),...
                "RelTol", testCase.d_rel_tol,...
                "d_zeta_fit did not reproduce the requested modal " +...
                "damping ratios for an exactly-determined system.")
            testCase.verifyEqual(struct_diag.d_zeta_residual,...
                zeros(2, 1), "AbsTol", testCase.d_abs_tol,...
                "struct_diag.d_zeta_residual was not ~0 for an " +...
                "exactly-determined system.")
        end

        function testZetaFitAndResidualForOverdeterminedSystem(testCase)
            % For an over-determined (least-squares) system, d_zeta_fit
            % must equal the target plus the independently-recomputed
            % residual, not necessarily equal to the target itself.

            d_MoIp = [1, 1];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.01];
            d_eigvec = [1, 1; -1, 0.5];

            [d_damp_int, ~, ~, ~, d_zeta_fit, struct_diag] =...
                CalcTorsDampFromModal(d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r);

            d_J_mat = diag(d_MoIp);
            d_omega_n = (2 * pi * (d_ft_cpm(:) / 60.0));
            d_zeta_fit_expected = zeros(2, 1);
            for idx_mode = 1:2
                d_phi = d_eigvec(:, idx_mode);
                d_J_modal_expected = (d_phi' * d_J_mat * d_phi);
                d_b_recomputed = ((diff(d_phi).^2).' *...
                    d_damp_int(1:end-1).');
                d_zeta_fit_expected(idx_mode) = d_b_recomputed /...
                    (2 * d_omega_n(idx_mode) * d_J_modal_expected);
            end

            testCase.verifyEqual(d_zeta_fit, d_zeta_fit_expected,...
                "RelTol", testCase.d_rel_tol,...
                "d_zeta_fit did not match an independent " +...
                "recomputation from the solved d_damp_int.")
            testCase.verifyEqual(struct_diag.d_zeta_residual,...
                (d_zeta_fit_expected - d_zeta_r(:)),...
                "RelTol", testCase.d_rel_tol,...
                "struct_diag.d_zeta_residual did not match " +...
                "d_zeta_fit - d_zeta_r.")
        end

        function testSquareSystemMatchesRayleighWhenZetaProportional(...
                testCase)
            % Stiffness-proportional Rayleigh damping (C = beta*K) gives
            % zeta_r = beta*omega_r/2, i.e. damping ratio PROPORTIONAL to
            % natural frequency, NOT equal across modes. So the
            % generalized solve only collapses onto the
            % stiffness-proportional solution when the target zeta_r
            % vector is built with that same proportionality (using the
            % beta implied by mode 1); it does NOT collapse onto that
            % solution for arbitrary equal zeta_r (see
            % testEqualZetaDoesNotMatchRayleigh below).

            d_MoIp = [1, 2, 3];
            d_kt = [500, 2000, 0];
            d_damp_int_zero = [0, 0, 0];
            d_damp_ext = [0.0, 0.0, 0.0];
            d_obs = [1 1 1 1 1 1];
            d_axial = ones(size(d_kt));

            i_station_skip = 1;
            y_max_tick_input = -1;

            % Make a first pass to calculate the undamped natural
            % frequencies and mode shapes
            [~, d_eigvec, d_ft_cpm, ~, ~] = CalcForcedTorsResp(...
                d_MoIp, d_kt, d_axial, d_damp_int_zero, d_damp_ext,...
                d_obs, i_station_skip, y_max_tick_input,...
                'b_no_plots', true);

            % Target mode 1 at zeta = 0.02 via Rayleigh, then derive the
            % proportional zeta_r for every mode from the same beta.
            d_zeta_mode1 = 0.02;
            [d_damp_int_ray, d_beta] = CalcRayleighStiffDamping(...
                d_kt, d_ft_cpm, d_zeta_mode1);
            d_omega_n = (2 * pi * (d_ft_cpm / 60.0));
            d_zeta_proportional = (d_beta * d_omega_n / 2);

            d_damp_int_gen = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_proportional);

            testCase.verifyEqual(numel(d_damp_int_gen),...
                numel(d_damp_int_ray),...
                'Failed to return expected number of elements')
            
            testCase.verifyEqual(d_damp_int_gen, d_damp_int_ray,...
                "RelTol", testCase.d_rel_tol,...
                "Generalized solve did not reduce to the Rayleigh " +...
                "result under proportional target zeta.")
        end

        function testEqualZetaDoesNotMatchRayleigh(testCase)
            % Regression test for a common misconception: setting the
            % SAME target zeta on every mode does NOT reproduce
            % stiffness-proportional Rayleigh damping (C = beta*K),
            % because its modal damping ratio scales with natural
            % frequency (zeta_r = beta*omega_r/2), not a constant.

            d_MoIp = [1, 2, 3];
            d_kt = [500, 2000, 0];
            d_damp_int_zero = [0, 0, 0];
            d_damp_ext = [0.0, 0.0, 0.0];
            d_obs = [1 1 1 1 1 1];
            d_axial = ones(size(d_kt));
            d_zeta_equal = [0.02, 0.02];

            [~, d_eigvec, d_ft_cpm, ~, ~] = CalcForcedTorsResp(...
                d_MoIp, d_kt, d_axial, d_damp_int_zero, d_damp_ext,...
                d_obs, 1, -1, 'b_no_plots', true);

            d_damp_int_gen = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_equal);
            d_damp_int_ray = CalcRayleighStiffDamping(...
                d_kt, d_ft_cpm, d_zeta_equal(1));

            testCase.verifyNotEqual(d_damp_int_gen, d_damp_int_ray,...
                "Equal target zeta unexpectedly matched Rayleigh; " +...
                "natural frequencies may have coincided.")
        end

        function testZeroTargetGivesZeroDamping(testCase)
            % All-zero target damping ratios must produce an all-zero
            % element damping vector regardless of mode shapes/inertia.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0, 0];
            d_eigvec = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5];

            d_damp_int = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r);

            testCase.verifyEqual(d_damp_int, [0, 0, 0],...
                "AbsTol", testCase.d_abs_tol,...
                "All-zero target damping ratios did not yield an " +...
                "all-zero damping vector.")
        end

        function testExtraEigvecColumnsAreIgnored(testCase)
            % Only the first numel(d_ft_cpm) columns of d_eigvec should
            % be used; extra trailing columns (e.g. an unused
            % higher/rigid-body mode) must not affect the result.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = 200;
            d_zeta_r = 0.02;
            d_eigvec_base = [1.0; 0.3; -0.6];
            d_eigvec_extra = [d_eigvec_base, [1.0; -0.4; 0.5]];

            d_damp_int_base = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec_base, d_ft_cpm, d_zeta_r);
            d_damp_int_extra = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec_extra, d_ft_cpm, d_zeta_r);

            testCase.verifyEqual(d_damp_int_extra, d_damp_int_base,...
                "AbsTol", testCase.d_abs_tol,...
                "Extra trailing eigenvector columns changed the result.")
        end

        function testNonSquareSystemWarns(testCase)
            % More targeted modes than shaft elements (or vice versa)
            % must raise the non-square-system warning.

            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.011];
            % Only 1 station/2 modes worth of shape data would normally
            % fail the row-count assertion, so instead under-determine
            % via a 4-station (3-element) system targeting 2 modes.
            d_MoIp_wide = [1, 2, 3, 4];
            d_eigvec_wide = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5; 0.2, 0.1];

            testCase.verifyWarning(@() CalcTorsDampFromModal(...
                d_MoIp_wide, d_eigvec_wide, d_ft_cpm, d_zeta_r),...
                'CalcTorsDampFromModal:NonSquareSystem',...
                "Non-square (elements ~= modes) system did not warn.")
        end

        function testNegativeDampingWarns(testCase)
            % Mode shapes / target ratios that require a negative
            % (non-physical) element damping coefficient must warn.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            % Heavily mismatched targets on nearly-parallel element
            % sensitivities push the least-squares solve negative.
            d_zeta_r = [0.05, 0.001];
            d_eigvec = [1.0, 1.0; 0.5, 0.51; 0.0, -0.02];

            testCase.verifyWarning(@() CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r),...
                'CalcTorsDampFromModal:NegativeDamping',...
                "Negative element damping solution did not warn.")
        end

        function testMismatchedRowCountErrors(testCase)
            % d_eigvec row count must match numel(d_MoIp).

            d_MoIp = [1, 2, 3];
            d_ft_cpm = 200;
            d_zeta_r = 0.02;
            d_eigvec_wrong_rows = [1.0; 0.3];

            testCase.verifyError(@() CalcTorsDampFromModal(...
                d_MoIp, d_eigvec_wrong_rows, d_ft_cpm, d_zeta_r),...
                ?MException,...
                "Mismatched d_eigvec row count did not error.")
        end

        function testTooFewEigvecColumnsErrors(testCase)
            % d_eigvec must supply at least one column per targeted mode.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.011];
            d_eigvec_one_col = [1.0; 0.3; -0.6];

            testCase.verifyError(@() CalcTorsDampFromModal(...
                d_MoIp, d_eigvec_one_col, d_ft_cpm, d_zeta_r),...
                ?MException,...
                "Too few d_eigvec columns did not error.")
        end

        function testNegativeDampingRatioErrors(testCase)
            % A negative target damping ratio is not physically valid.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = 200;
            d_zeta_r = -0.01;
            d_eigvec = [1.0; 0.3; -0.6];

            testCase.verifyError(@() CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r),...
                ?MException,...
                "A negative target damping ratio did not error.")
        end

        function testDefaultUncertaintyIsZero(testCase)
            % With neither uncertainty parameter supplied, d_u_damp_int
            % must be all zero (sequential perturbation skipped).

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.011];
            d_eigvec = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5];

            [~, ~, ~, d_u_damp_int] = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r);

            testCase.verifyEqual(d_u_damp_int, [0, 0, 0],...
                "AbsTol", testCase.d_abs_tol,...
                "Omitting both uncertainty inputs did not yield an " +...
                "all-zero d_u_damp_int.")
        end

        function testUncertaintyFromFtCpmMatchesManualPerturbation(...
                testCase)
            % The d_u_ft_cpm contribution to d_u_damp_int must match an
            % independent sequential-perturbation assembled here from
            % plain public calls (Figliola & Beasley eq. 5.12-5.15):
            % perturb each mode's natural frequency +/- its uncertainty,
            % re-solve, and root-sum-square the average absolute deltas.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.011];
            d_eigvec = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5];
            d_u_ft_cpm = [3, 5];

            [d_damp_int, ~, ~, d_u_damp_int] = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_ft_cpm', d_u_ft_cpm);

            d_damp_int_elem = d_damp_int(1:end-1);
            d_var_manual = zeros(1, numel(d_damp_int_elem));
            for idx_mode = 1:2
                d_ft_cpm_plus = d_ft_cpm;
                d_ft_cpm_plus(idx_mode) = (d_ft_cpm_plus(idx_mode) +...
                    d_u_ft_cpm(idx_mode));
                d_damp_int_plus = CalcTorsDampFromModal(...
                    d_MoIp, d_eigvec, d_ft_cpm_plus, d_zeta_r);

                d_ft_cpm_minus = d_ft_cpm;
                d_ft_cpm_minus(idx_mode) = (d_ft_cpm_minus(idx_mode) -...
                    d_u_ft_cpm(idx_mode));
                d_damp_int_minus = CalcTorsDampFromModal(...
                    d_MoIp, d_eigvec, d_ft_cpm_minus, d_zeta_r);

                d_delta = ((abs(d_damp_int_plus(1:end-1) -...
                    d_damp_int_elem) + abs(d_damp_int_minus(1:end-1) -...
                    d_damp_int_elem)) / 2.0);
                d_var_manual = (d_var_manual + d_delta.^2);
            end
            d_u_damp_int_manual = [sqrt(d_var_manual), 0];

            testCase.verifyEqual(d_u_damp_int, d_u_damp_int_manual,...
                "RelTol", testCase.d_rel_tol,...
                "d_u_ft_cpm-only uncertainty did not match a manually " +...
                "assembled sequential perturbation.")
            testCase.verifyGreaterThan(d_u_damp_int(1:end-1), 0,...
                "Nonzero d_u_ft_cpm should yield nonzero uncertainty.")
        end

        function testUncertaintyFromMoIpMatchesManualPerturbation(...
                testCase)
            % The d_u_MoIp contribution to d_u_damp_int must match an
            % independent sequential perturbation assembled here from
            % plain public calls: perturb each station's polar mass
            % moment +/- its uncertainty, re-solve, and root-sum-square
            % the average absolute deltas.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.011];
            d_eigvec = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5];
            d_u_MoIp = [0.1, 0.2, 0.3];

            [d_damp_int, ~, ~, d_u_damp_int] = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_MoIp', d_u_MoIp);

            d_damp_int_elem = d_damp_int(1:end-1);
            d_var_manual = zeros(1, numel(d_damp_int_elem));
            for idx_stat = 1:3
                d_MoIp_plus = d_MoIp;
                d_MoIp_plus(idx_stat) = (d_MoIp_plus(idx_stat) +...
                    d_u_MoIp(idx_stat));
                d_damp_int_plus = CalcTorsDampFromModal(...
                    d_MoIp_plus, d_eigvec, d_ft_cpm, d_zeta_r);

                d_MoIp_minus = d_MoIp;
                d_MoIp_minus(idx_stat) = (d_MoIp_minus(idx_stat) -...
                    d_u_MoIp(idx_stat));
                d_damp_int_minus = CalcTorsDampFromModal(...
                    d_MoIp_minus, d_eigvec, d_ft_cpm, d_zeta_r);

                d_delta = ((abs(d_damp_int_plus(1:end-1) -...
                    d_damp_int_elem) + abs(d_damp_int_minus(1:end-1) -...
                    d_damp_int_elem)) / 2.0);
                d_var_manual = (d_var_manual + d_delta.^2);
            end
            d_u_damp_int_manual = [sqrt(d_var_manual), 0];

            testCase.verifyEqual(d_u_damp_int, d_u_damp_int_manual,...
                "RelTol", testCase.d_rel_tol,...
                "d_u_MoIp-only uncertainty did not match a manually " +...
                "assembled sequential perturbation.")
            testCase.verifyGreaterThan(d_u_damp_int(1:end-1), 0,...
                "Nonzero d_u_MoIp should yield nonzero uncertainty.")
        end

        function testUncertaintyFromEigvecMatchesManualPerturbation(...
                testCase)
            % The d_u_eigvec contribution to d_u_damp_int must match an
            % independent sequential perturbation assembled here from
            % plain public calls: perturb each d_eigvec entry +/- its
            % own uncertainty, re-solve, and root-sum-square the
            % average absolute deltas.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.011];
            d_eigvec = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5];
            d_u_eigvec = [0.01, 0.02; 0.03, 0.04; 0.05, 0.06];

            [d_damp_int, ~, ~, d_u_damp_int] = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_eigvec', d_u_eigvec);

            d_damp_int_elem = d_damp_int(1:end-1);
            d_var_manual = zeros(1, numel(d_damp_int_elem));
            for idx_mode = 1:2
                for idx_stat = 1:3
                    d_eigvec_plus = d_eigvec;
                    d_eigvec_plus(idx_stat, idx_mode) =...
                        (d_eigvec(idx_stat, idx_mode) +...
                        d_u_eigvec(idx_stat, idx_mode));
                    d_damp_int_plus = CalcTorsDampFromModal(...
                        d_MoIp, d_eigvec_plus, d_ft_cpm, d_zeta_r);

                    d_eigvec_minus = d_eigvec;
                    d_eigvec_minus(idx_stat, idx_mode) =...
                        (d_eigvec(idx_stat, idx_mode) -...
                        d_u_eigvec(idx_stat, idx_mode));
                    d_damp_int_minus = CalcTorsDampFromModal(...
                        d_MoIp, d_eigvec_minus, d_ft_cpm, d_zeta_r);

                    d_delta = ((abs(d_damp_int_plus(1:end-1) -...
                        d_damp_int_elem) + abs(d_damp_int_minus(1:end-1) -...
                        d_damp_int_elem)) / 2.0);
                    d_var_manual = (d_var_manual + d_delta.^2);
                end
            end
            d_u_damp_int_manual = [sqrt(d_var_manual), 0];

            testCase.verifyEqual(d_u_damp_int, d_u_damp_int_manual,...
                "RelTol", testCase.d_rel_tol,...
                "d_u_eigvec-only uncertainty did not match a manually " +...
                "assembled sequential perturbation.")
            testCase.verifyGreaterThan(d_u_damp_int(1:end-1), 0,...
                "Nonzero d_u_eigvec should yield nonzero uncertainty.")
        end

        function testUncertaintyCombinesAllSourcesViaRSS(testCase)
            % When all three uncertainty sources are supplied together,
            % the result must equal the root-sum-square of each source's
            % independently-computed contribution (no cross terms).

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.011];
            d_eigvec = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5];
            d_u_MoIp = [0.1, 0.2, 0.3];
            d_u_ft_cpm = [3, 5];
            d_u_eigvec = [0.01, 0.02; 0.03, 0.04; 0.05, 0.06];

            [~, ~, ~, d_u_damp_int_moip_only] = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_MoIp', d_u_MoIp);
            [~, ~, ~, d_u_damp_int_ft_only] = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_ft_cpm', d_u_ft_cpm);
            [~, ~, ~, d_u_damp_int_eig_only] = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_eigvec', d_u_eigvec);
            [~, ~, ~, d_u_damp_int_combined] = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_MoIp', d_u_MoIp, 'd_u_eigvec', d_u_eigvec,...
                'd_u_ft_cpm', d_u_ft_cpm);

            d_u_damp_int_expected = sqrt(d_u_damp_int_moip_only.^2 +...
                d_u_damp_int_ft_only.^2 + d_u_damp_int_eig_only.^2);

            testCase.verifyEqual(d_u_damp_int_combined,...
                d_u_damp_int_expected, "RelTol", testCase.d_rel_tol,...
                "Combined uncertainty did not equal the RSS of the " +...
                "individual d_u_MoIp-only, d_u_eigvec-only, and " +...
                "d_u_ft_cpm-only results.")
        end

        function testUDampIntSizeAndPaddingMatchesDampInt(testCase)
            % d_u_damp_int must be the same size as d_damp_int, with the
            % same trailing-zero padding convention.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.011];
            d_eigvec = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5];
            d_u_ft_cpm = [3, 5];

            [d_damp_int, ~, ~, d_u_damp_int] = CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_ft_cpm', d_u_ft_cpm);

            testCase.verifyEqual(numel(d_u_damp_int),...
                numel(d_damp_int),...
                "d_u_damp_int did not have one entry per d_MoIp station.")
            testCase.verifyEqual(d_u_damp_int(end), 0,...
                "AbsTol", testCase.d_abs_tol,...
                "d_u_damp_int's trailing pad element was not zero.")
        end

        function testMismatchedEigvecUncertaintyShapeErrors(testCase)
            % d_u_eigvec must be the same size as d_eigvec.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.011];
            d_eigvec = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5];
            d_u_eigvec_wrong_shape = [0.01, 0.02; 0.03, 0.04];

            testCase.verifyError(@() CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_eigvec', d_u_eigvec_wrong_shape),...
                ?MException,...
                "Mismatched d_u_eigvec size did not error.")
        end

        function testMismatchedFtCpmUncertaintyLengthErrors(testCase)
            % d_u_ft_cpm must be the same length as d_ft_cpm.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.011];
            d_eigvec = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5];
            d_u_ft_cpm_wrong_length = [3, 5, 7];

            testCase.verifyError(@() CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_ft_cpm', d_u_ft_cpm_wrong_length),...
                ?MException,...
                "Mismatched d_u_ft_cpm length did not error.")
        end

        function testMismatchedMoIpUncertaintyLengthErrors(testCase)
            % d_u_MoIp must be the same length as d_MoIp.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.02, 0.011];
            d_eigvec = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5];
            d_u_MoIp_wrong_length = [0.1, 0.2];

            testCase.verifyError(@() CalcTorsDampFromModal(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_MoIp', d_u_MoIp_wrong_length),...
                ?MException,...
                "Mismatched d_u_MoIp length did not error.")
        end
    end
end
