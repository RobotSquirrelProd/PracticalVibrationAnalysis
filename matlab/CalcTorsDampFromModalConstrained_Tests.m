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
% This test harness exercises the constrained/regularized modal-target
% internal damping back-solve (CalcTorsDampFromModalConstrained), per the
% required test list in Dynamical_Torsional/CalcTorsDampConstrained.md
% section 20.
%
% DEVELOPMENT NOTES
% This file has been structured to run in MATLAB's unit test environment:
%   results = runtests("CalcTorsDampFromModalConstrained_Tests.m");
%   table(results)
%
% CalcTorsDampFromModalConstrained.m uses a self-contained BVLS solver
% (base MATLAB only), so no tests here require any additional toolbox.
%
classdef CalcTorsDampFromModalConstrained_Tests < matlab.unittest.TestCase

    properties (Constant, Access = private)
        d_rel_tol = 1e-6
        d_abs_tol = 1e-9
    end

    methods (Test)

        function testKnownExactRealizableSolutionRecoversTruth(testCase)
            % Pick a known, comfortably-positive elemental damping
            % vector, derive the exact target zeta from it via the
            % documented A_zeta formula (independent of the function
            % under test), and verify the default (c >= 0) constrained
            % solve recovers it exactly.

            [d_MoIp, d_eigvec, d_ft_cpm] = testCase.localBaseSystem();
            d_c_true = [40; 25];
            d_zeta_r = testCase.localReferenceZeta(...
                d_MoIp, d_eigvec, d_ft_cpm, d_c_true);

            [d_damp_int, ~, d_zeta_fit] =...
                CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r);

            testCase.verifyEqual(d_damp_int(1:2).', d_c_true,...
                "RelTol", testCase.d_rel_tol,...
                "Constrained solve did not recover the known " +...
                "realizable damping vector.")
            testCase.verifyEqual(d_zeta_fit, d_zeta_r,...
                "RelTol", testCase.d_rel_tol,...
                "Reproduced damping ratios did not match the " +...
                "exactly realizable target.")
        end

        function testNegativeUnconstrainedSolutionStaysNonNegative(...
                testCase)
            % Reuses the mode shapes / targets from
            % CalcTorsDampFromModal_Tests.testNegativeDampingWarns, which
            % is confirmed to require a negative (non-physical) element
            % via the unconstrained backslash solve. The constrained
            % function must stay non-negative (default bounds) and
            % report a nonzero modal fit error rather than silently
            % returning an infeasible/incorrect result.

            d_MoIp = [1, 2, 3];
            d_ft_cpm = [200, 400];
            d_zeta_r = [0.05, 0.001];
            d_eigvec = [1.0, 1.0; 0.5, 0.51; 0.0, -0.02];

            [d_damp_int, ~, ~, ~, struct_diag] =...
                CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r);

            testCase.verifyGreaterThanOrEqual(d_damp_int(1:end-1), 0,...
                "Constrained solve returned negative (non-physical) " +...
                "elemental damping.")
            testCase.verifyGreaterThan(struct_diag.d_rmse_zeta, 1e-6,...
                "Expected a detectable modal fit error when the " +...
                "unconstrained target is infeasible under c >= 0.")
        end

        function testExactManufacturerDampingIsHonored(testCase)
            % Equal lower/upper bounds on one element must pin it to the
            % exact manufacturer value regardless of the modal fit.

            [d_MoIp, d_eigvec, d_ft_cpm] = testCase.localBaseSystem();
            d_c_true = [40; 25];
            d_zeta_r = testCase.localReferenceZeta(...
                d_MoIp, d_eigvec, d_ft_cpm, d_c_true);

            d_exact_value = 100;
            d_lb = [d_exact_value; 0];
            d_ub = [d_exact_value; inf];

            d_damp_int = CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_damp_lb', d_lb, 'd_damp_ub', d_ub);

            testCase.verifyEqual(d_damp_int(1), d_exact_value,...
                "AbsTol", testCase.d_abs_tol,...
                "Exact manufacturer damping value was not honored.")
        end

        function testManufacturerBoundsAreRespected(testCase)
            % A bounded (not exact) manufacturer range must be honored.

            [d_MoIp, d_eigvec, d_ft_cpm] = testCase.localBaseSystem();
            d_c_true = [40; 25];
            d_zeta_r = testCase.localReferenceZeta(...
                d_MoIp, d_eigvec, d_ft_cpm, d_c_true);

            d_lb = [0; 20];
            d_ub = [inf; 22];

            d_damp_int = CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_damp_lb', d_lb, 'd_damp_ub', d_ub);

            testCase.verifyGreaterThanOrEqual(d_damp_int(2), 20,...
                "Solved damping fell below its manufacturer lower " +...
                "bound.")
            testCase.verifyLessThanOrEqual(d_damp_int(2), 22,...
                "Solved damping exceeded its manufacturer upper bound.")
        end

        function testIllConditionedSystemWarnsAndFlags(testCase)
            % Two modes with near-identical elemental influence rows
            % (d_G) make the modal-to-elemental map nearly singular by
            % construction; this must be flagged both by warning and by
            % struct_diag.d_condition_number.

            d_MoIp = [1; 1; 1];
            d_ft_cpm = [200; 205];
            d_zeta_r = [0.02; 0.021];
            d_delta = 1e-6;
            d_eigvec = [0, 0; -1, -1; -2, (-2 - d_delta)];

            % Independent reference conditioning check on the same G
            % matrix the function itself will build.
            d_phi1 = d_eigvec(:, 1);
            d_phi2 = d_eigvec(:, 2);
            d_G_ref = [(diff(d_phi1).^2).'; (diff(d_phi2).^2).'];
            d_cond_ref = cond(d_G_ref);

            testCase.verifyGreaterThan(d_cond_ref, 1e4,...
                "Test fixture did not produce an ill-conditioned " +...
                "reference G matrix; adjust d_delta.")

            testCase.verifyWarning(@() CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r),...
                'CalcTorsDampFromModalConstrained:IllConditioned',...
                "Ill-conditioned system did not warn.")

            [~, ~, ~, ~, struct_diag] = CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r);

            testCase.verifyEqual(struct_diag.d_condition_number,...
                d_cond_ref, "RelTol", 1e-6,...
                "struct_diag.d_condition_number did not match the " +...
                "independently computed cond(d_G).")
            testCase.verifyGreaterThan(struct_diag.d_condition_number,...
                1e4, "Ill-conditioned system was not flagged in " +...
                "struct_diag.")
        end

        function testRegularizationGroupsRespectPhysicalBoundaries(...
                testCase)
            % 4 stations / 3 elements, one targeted mode. Elements 1-2
            % share a nonzero group (physically homogeneous region);
            % element 3 is in a different group with no smoothing
            % partner. A dominant smoothing + prior regularization
            % (modal term made negligible via a tiny target) must pull
            % elements 1-2 toward their averaged prior while leaving
            % element 3 at its own prior, i.e. smoothing must not cross
            % the group boundary.

            d_MoIp = [1; 1; 1; 1];
            d_eigvec = [1; 0.9; 0.7; 0.3];
            d_ft_cpm = 100;
            d_zeta_r = 1e-6;

            d_damp_prior = [10; 30; 50];
            i_reg_group = [1; 1; 2];

            d_damp_int = CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_damp_prior', d_damp_prior,...
                'd_lambda_prior', 1.0,...
                'd_lambda_smooth', 1e4,...
                'i_reg_group', i_reg_group);

            testCase.verifyEqual(d_damp_int(1), d_damp_int(2),...
                "AbsTol", 0.5,...
                "Smoothing failed to pull same-group elements 1/2 " +...
                "together.")
            testCase.verifyEqual(d_damp_int(1), 20, "AbsTol", 0.5,...
                "Smoothed elements 1/2 did not settle near the " +...
                "average of their individual priors.")
            testCase.verifyEqual(d_damp_int(3), 50, "AbsTol", 0.5,...
                "Element 3 (isolated group) drifted away from its " +...
                "own prior; smoothing may have crossed the group " +...
                "boundary.")
        end

        function testRegularizationTiesNonAdjacentGroupMembers(testCase)
            % 6 stations / 5 elements, one targeted mode. Elements 1 and
            % 5 share a nonzero group despite NOT being adjacent (with
            % elements 2-4 belonging to a separate group in between);
            % dominant smoothing + prior regularization must still pull
            % elements 1 and 5 together, toward the average of their own
            % priors, while elements 2-4 (a contiguous group) separately
            % converge toward the average of theirs.

            d_MoIp = ones(6, 1);
            d_eigvec = [1; 0.9; 0.8; 0.7; 0.6; 0.5];
            d_ft_cpm = 100;
            d_zeta_r = 1e-6;

            d_damp_prior = [10; 5; 15; 25; 50];
            i_reg_group = [1; 2; 2; 2; 1];

            d_damp_int = CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_damp_prior', d_damp_prior,...
                'd_lambda_prior', 1.0,...
                'd_lambda_smooth', 1e4,...
                'i_reg_group', i_reg_group);

            testCase.verifyEqual(d_damp_int(1), d_damp_int(5),...
                "AbsTol", 0.5,...
                "Smoothing failed to pull non-adjacent same-group " +...
                "elements 1/5 together.")
            testCase.verifyEqual(d_damp_int(1), 30, "AbsTol", 0.5,...
                "Non-adjacent tied elements 1/5 did not settle near " +...
                "the average of their individual priors.")
            testCase.verifyEqual(d_damp_int(2), d_damp_int(3),...
                "AbsTol", 0.5,...
                "Smoothing failed to pull contiguous same-group " +...
                "elements 2/3 together.")
            testCase.verifyEqual(d_damp_int(3), d_damp_int(4),...
                "AbsTol", 0.5,...
                "Smoothing failed to pull contiguous same-group " +...
                "elements 3/4 together.")
            testCase.verifyEqual(d_damp_int(2), 15, "AbsTol", 0.5,...
                "Contiguous group 2-3-4 did not settle near the " +...
                "average of their individual priors.")
        end

        function testStiffnessScalingGivesProportionalDamping(testCase)
            % Elements 1-2 share a group but differ in stiffness; element
            % 3 is outside the group. With dominant smoothing, c = b*s for
            % the group, where s = k/mean(k) = [0.5; 1.5]. Minimizing the
            % prior term (0.5*b - 30)^2 + (1.5*b - 10)^2 gives b = 12, so
            % c = [6; 18]. Element 3 must stay at its own prior.

            [d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r] =...
                testCase.localRegGroupSystem();

            d_kt = [100; 300; 200];
            [d_damp_int, ~, ~, ~, struct_diag] =...
                CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_damp_prior', [30; 10; 50],...
                'd_lambda_prior', 1.0,...
                'd_lambda_smooth', 1e4,...
                'i_reg_group', [1; 1; 2],...
                'd_kt', d_kt);

            testCase.verifyEqual(d_damp_int(1) / d_kt(1),...
                d_damp_int(2) / d_kt(2), "RelTol", testCase.d_rel_tol,...
                "Grouped elements did not reach equal " +...
                "damping-to-stiffness ratios.")
            testCase.verifyEqual(d_damp_int(1:3), [6, 18, 50],...
                "AbsTol", 0.01,...
                "Stiffness-scaled solution did not match the " +...
                "hand-calculated damping.")
            testCase.verifyEqual(struct_diag.d_reg_scale,...
                [0.5; 1.5; 1.0], "AbsTol", testCase.d_abs_tol,...
                "struct_diag.d_reg_scale did not match k/mean(k).")
        end

        function testEqualStiffnessMatchesOmittedStiffness(testCase)
            % Equal stiffness within the group must reproduce the
            % equal-damping result, regardless of the stiffness outside
            % the group. The N-element form with a trailing zero is used
            % to match the repository d_kt convention. Moderate smoothing
            % keeps the grouped elements unequal, so a change in the
            % effective smoothing strength would be detected.

            [d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r] =...
                testCase.localRegGroupSystem();
            c_args = {'d_damp_prior', [30; 10; 50],...
                'd_lambda_prior', 1.0,...
                'd_lambda_smooth', 1.0,...
                'i_reg_group', [1; 1; 2]};

            d_damp_omitted = CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r, c_args{:});
            d_damp_equal = CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r, c_args{:},...
                'd_kt', [200, 200, 700, 0]);

            testCase.verifyEqual(d_damp_equal, d_damp_omitted,...
                "RelTol", testCase.d_rel_tol,...
                "Equal within-group stiffness changed the result.")
        end

        function testInvalidStiffnessErrors(testCase)
            % A wrong-length d_kt and zero stiffness on a grouped
            % element must both be rejected.

            [d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r] =...
                testCase.localRegGroupSystem();
            c_args = {'d_lambda_smooth', 1.0, 'i_reg_group', [1; 1; 2]};

            testCase.verifyError(@() CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r, c_args{:},...
                'd_kt', [100; 300]),...
                'CalcTorsDampFromModalConstrained:InvalidElementVectorSize',...
                "Wrong-length d_kt was not rejected.")
            testCase.verifyError(@() CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r, c_args{:},...
                'd_kt', [0; 300; 200]),...
                'CalcTorsDampFromModalConstrained:InvalidStiffness',...
                "Zero stiffness on a grouped element was not rejected.")
        end

        function testZeroRegularizationMatchesDirectBoundedLeastSquares(...
                testCase)
            % With d_lambda_prior = d_lambda_smooth = 0 (defaults) and
            % default bounds (c >= 0), the result must match base
            % MATLAB's lsqnonneg applied directly to the modal term
            % alone (independent reference, requires no toolbox).

            d_MoIp = [1; 1];
            d_eigvec = [1, 1; -1, 0.5];
            d_ft_cpm = [200; 400];
            d_zeta_r = [0.02; 0.01];

            d_damp_int = CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r);

            d_A_zeta_ref = localReferenceAZeta(d_MoIp, d_eigvec, d_ft_cpm);
            d_c_direct = lsqnonneg(d_A_zeta_ref, d_zeta_r);

            testCase.verifyEqual(d_damp_int(1), d_c_direct,...
                "RelTol", testCase.d_rel_tol,...
                "Zero-regularization result did not match lsqnonneg " +...
                "applied directly to the modal term.")
        end

        function testModalWeightingReducesResidualForHigherConfidenceMode(...
                testCase)
            % Single-element, two-mode overdetermined system with
            % deliberately conflicting targets: raising one mode's
            % weight must shrink that mode's own residual relative to
            % equal weighting (a general property of weighted least
            % squares), at the cost of the other mode's residual.

            d_MoIp = [1; 1];
            d_eigvec = [1, 1; -1, 0.5];
            d_ft_cpm = [200; 400];
            d_zeta_r = [0.02; 0.01];

            [~, ~, d_zeta_fit_equal] = CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r);
            d_resid_equal = abs(d_zeta_fit_equal(2) - d_zeta_r(2));

            [~, ~, d_zeta_fit_weighted] =...
                CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_mode_weight', [1; 100]);
            d_resid_weighted = abs(d_zeta_fit_weighted(2) - d_zeta_r(2));

            testCase.verifyLessThan(d_resid_weighted, d_resid_equal,...
                "Giving mode 2 higher confidence (weight) did not " +...
                "shrink its own residual relative to equal weighting.")
        end

        function testUncertaintyPropagation(testCase)
            % Zero uncertainty (defaults) must return all-zero
            % d_u_damp_int; a modest, comfortably-interior d_u_MoIp must
            % propagate to a nonzero uncertainty without disturbing the
            % active set.

            [d_MoIp, d_eigvec, d_ft_cpm] = testCase.localBaseSystem();
            d_c_true = [40; 25];
            d_zeta_r = testCase.localReferenceZeta(...
                d_MoIp, d_eigvec, d_ft_cpm, d_c_true);

            [~, ~, ~, d_u_damp_int_zero] =...
                CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r);

            testCase.verifyEqual(d_u_damp_int_zero(1:end-1),...
                zeros(1, 2), "AbsTol", testCase.d_abs_tol,...
                "Default (zero) uncertainty inputs did not return " +...
                "an all-zero d_u_damp_int.")

            d_u_MoIp = (0.01 * d_MoIp);
            [~, ~, ~, d_u_damp_int, struct_diag] =...
                CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_MoIp', d_u_MoIp);

            testCase.verifyGreaterThan(sum(d_u_damp_int(1:end-1)), 0,...
                "Nonzero d_u_MoIp did not propagate to a nonzero " +...
                "d_u_damp_int.")
            testCase.verifyEqual(struct_diag.i_n_active_set_changes, 0,...
                "A small, comfortably-interior perturbation " +...
                "unexpectedly changed the active set.")
        end

        function testZetaFitUncertaintyPropagation(testCase)
            % Zero uncertainty (defaults) must return an all-zero
            % d_u_zeta_fit; a modest, comfortably-interior d_u_MoIp must
            % propagate to a nonzero d_u_zeta_fit without disturbing the
            % active set. d_u_zeta_fit is checked both as the 6th
            % positional output and as struct_diag.d_u_zeta_fit.

            [d_MoIp, d_eigvec, d_ft_cpm] = testCase.localBaseSystem();
            d_c_true = [40; 25];
            d_zeta_r = testCase.localReferenceZeta(...
                d_MoIp, d_eigvec, d_ft_cpm, d_c_true);

            [~, ~, ~, ~, ~, d_u_zeta_fit_zero] =...
                CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r);

            testCase.verifyEqual(d_u_zeta_fit_zero, zeros(2, 1),...
                "AbsTol", testCase.d_abs_tol,...
                "Default (zero) uncertainty inputs did not return " +...
                "an all-zero d_u_zeta_fit.")

            d_u_MoIp = (0.01 * d_MoIp);
            [~, ~, ~, ~, struct_diag, d_u_zeta_fit] =...
                CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_MoIp', d_u_MoIp);

            testCase.verifyGreaterThan(sum(d_u_zeta_fit), 0,...
                "Nonzero d_u_MoIp did not propagate to a nonzero " +...
                "d_u_zeta_fit.")
            testCase.verifyEqual(struct_diag.d_u_zeta_fit, d_u_zeta_fit,...
                "AbsTol", testCase.d_abs_tol,...
                "struct_diag.d_u_zeta_fit did not match the " +...
                "6th-output d_u_zeta_fit.")
            testCase.verifyEqual(struct_diag.i_n_active_set_changes, 0,...
                "A small, comfortably-interior perturbation " +...
                "unexpectedly changed the active set.")
        end

        function testRepositoryPaddingConvention(testCase)
            % The trailing (Nth) entry of both d_damp_int and
            % d_u_damp_int must always be 0.

            [d_MoIp, d_eigvec, d_ft_cpm] = testCase.localBaseSystem();
            d_c_true = [40; 25];
            d_zeta_r = testCase.localReferenceZeta(...
                d_MoIp, d_eigvec, d_ft_cpm, d_c_true);

            [d_damp_int, ~, ~, d_u_damp_int] =...
                CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r);

            testCase.verifyEqual(d_damp_int(end), 0,...
                "Trailing d_damp_int entry was not padded with 0.")
            testCase.verifyEqual(d_u_damp_int(end), 0,...
                "Trailing d_u_damp_int entry was not padded with 0.")
        end

        function testLocalDampingAssumptionFlag(testCase)
            % Forcing one element to a large exact value pushes its
            % isolated contribution to a mode's damping ratio above the
            % documented threshold; a small exact value must not.

            [d_MoIp, d_eigvec, d_ft_cpm] = testCase.localBaseSystem();
            d_zeta_r = [0.02; 0.011];

            d_lb_high = [100; 0];
            d_ub_high = [100; inf];

            testCase.verifyWarning(@() CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_damp_lb', d_lb_high, 'd_damp_ub', d_ub_high),...
                'CalcTorsDampFromModalConstrained:LocalDampingAssumptionViolated',...
                "A dominant single-element contribution did not warn.")

            [~, ~, ~, ~, struct_diag_high] =...
                CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_damp_lb', d_lb_high, 'd_damp_ub', d_ub_high);
            testCase.verifyTrue(struct_diag_high.b_local_damping_flag,...
                "b_local_damping_flag was not set for a dominant " +...
                "single-element contribution.")

            d_lb_low = [10; 0];
            d_ub_low = [10; inf];

            [~, ~, ~, ~, struct_diag_low] =...
                CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_damp_lb', d_lb_low, 'd_damp_ub', d_ub_low);

            testCase.verifyFalse(struct_diag_low.b_local_damping_flag,...
                "b_local_damping_flag was unexpectedly set for a " +...
                "modest single-element contribution.")
        end

        function testPerturbationActiveSetStability(testCase)
            % A tight upper bound just above the nominal (comfortably
            % feasible/inactive) exact solution, combined with a
            % moderate d_u_ft_cpm perturbation on mode 1, is
            % analytically shown (see conversation notes) to push the
            % exact solve for element 1 above that bound for one
            % perturbation direction, flipping it from inactive to
            % active. A second call with a tiny perturbation, and no
            % tight bound, must leave the active set unchanged.

            [d_MoIp, d_eigvec, d_ft_cpm] = testCase.localBaseSystem();
            d_c_true = [40; 25];
            d_zeta_r = testCase.localReferenceZeta(...
                d_MoIp, d_eigvec, d_ft_cpm, d_c_true);

            d_ub = [40.0005; inf];
            d_u_ft_cpm = [20; 0];

            testCase.verifyWarning(@() CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_damp_ub', d_ub, 'd_u_ft_cpm', d_u_ft_cpm),...
                'CalcTorsDampFromModalConstrained:UnstablePerturbationActiveSet',...
                "A perturbation-induced active-set change did not warn.")

            [~, ~, ~, ~, struct_diag_unstable] =...
                CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_damp_ub', d_ub, 'd_u_ft_cpm', d_u_ft_cpm);

            testCase.verifyTrue(...
                struct_diag_unstable.b_active_set_changed(1),...
                "Element 1 was not flagged as active-set-unstable.")
            testCase.verifyGreaterThan(...
                struct_diag_unstable.i_n_active_set_changes, 0,...
                "i_n_active_set_changes was not incremented.")

            d_u_ft_cpm_small = [1; 0];
            [~, ~, ~, ~, struct_diag_stable] =...
                CalcTorsDampFromModalConstrained(...
                d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
                'd_u_ft_cpm', d_u_ft_cpm_small);

            testCase.verifyEqual(struct_diag_stable.i_n_active_set_changes,...
                0, "A small perturbation with no tight bound " +...
                "unexpectedly changed the active set.")
            testCase.verifyFalse(...
                any(struct_diag_stable.b_active_set_changed),...
                "b_active_set_changed was not all false for a " +...
                "stable perturbation case.")
        end

    end

    methods (Access = private)

        function [d_MoIp, d_eigvec, d_ft_cpm] = localBaseSystem(~)
            % Shared 3-station / 2-element / 2-mode fixture used across
            % most tests; mode shapes chosen arbitrarily but distinct so
            % A_zeta is invertible (reused from
            % CalcTorsDampFromModal_Tests.m).
            d_MoIp = [1; 2; 3];
            d_ft_cpm = [200; 400];
            d_eigvec = [1.0, 1.0; 0.3, -0.4; -0.6, 0.5];
        end

        function [d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r] =...
                localRegGroupSystem(~)
            % 4-station / 3-element / 1-mode fixture from
            % testRegularizationGroupsRespectPhysicalBoundaries; the tiny
            % target makes the modal term negligible next to the prior.
            d_MoIp = [1; 1; 1; 1];
            d_eigvec = [1; 0.9; 0.7; 0.3];
            d_ft_cpm = 100;
            d_zeta_r = 1e-6;
        end

        function d_zeta_r = localReferenceZeta(~, d_MoIp, d_eigvec,...
                d_ft_cpm, d_c_true)
            % Independently derives the exact target zeta from a known
            % elemental damping vector, via the documented A_zeta
            % formula (not by calling the function under test).
            d_A_zeta_ref = localReferenceAZeta(d_MoIp, d_eigvec, d_ft_cpm);
            d_zeta_r = (d_A_zeta_ref * d_c_true);
        end

    end

end

% ABOUT
% Shared reference implementation of the A_zeta formula (section 3 of
% CalcTorsDampConstrained.md), independent of
% CalcTorsDampFromModalConstrained itself, used to construct known
% exactly-realizable test fixtures and to cross-check
% struct_diag.d_A_zeta.
%
% INPUT
% d_MoIp   (REQUIRED, NUMERIC VECTOR) Polar mass moment of inertia per
%          station, kg-m^2.
% d_eigvec (REQUIRED, NUMERIC MATRIX) Mode shape matrix, one column per
%          targeted mode.
% d_ft_cpm (REQUIRED, NUMERIC VECTOR) Natural frequency per targeted
%          mode, CPM.
%
% OUTPUT
% d_A_zeta_ref (NUMERIC) Modal-to-elemental damping-ratio influence
%          matrix, i_n_modes x i_n_elem.
function d_A_zeta_ref = localReferenceAZeta(d_MoIp, d_eigvec,...
    d_ft_cpm)

d_MoIp = d_MoIp(:);
d_ft_cpm = d_ft_cpm(:);
i_n_modes = numel(d_ft_cpm);
i_n_elem = (numel(d_MoIp) - 1);
d_J_mat = diag(d_MoIp);
d_omega_n = (2 * pi * (d_ft_cpm / 60.0));

d_A_zeta_ref = zeros(i_n_modes, i_n_elem);
for idx_mode = 1:i_n_modes
    d_phi = d_eigvec(:, idx_mode);
    d_J_r = (d_phi.' * d_J_mat * d_phi);
    d_A_zeta_ref(idx_mode, :) = ((diff(d_phi).^2).' /...
        (2 * d_omega_n(idx_mode) * d_J_r));
end

end
