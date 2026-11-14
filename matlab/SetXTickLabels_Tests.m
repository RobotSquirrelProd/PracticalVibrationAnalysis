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
% This test harness exercises SetXTickLabels.
%
% DEVELOPMENT NOTES
% This file has been structured to run in MATLAB's unit test environment:
%   results = runtests("SetXTickLabels_Tests.m");
%   table(results)
%
% Last run: 22 Aug 2026
% Totals:
%    5 Passed, 0 Failed, 0 Incomplete.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
classdef SetXTickLabels_Tests < matlab.unittest.TestCase

    methods (TestMethodTeardown)
        function closeFigures(~)
            close all
        end
    end

    methods (Test)

        function testTicksLandOnStations(testCase)

            h_fig = figure('Visible', 'off');
            h_axes = axes(h_fig);
            d_axial_sum = [0 1 2 3 4];

            SetXTickLabels(h_axes, d_axial_sum, 5, 1, true)

            testCase.verifyEqual(h_axes.XTick, d_axial_sum, ...
                "XTick locations did not match the station locations.");
        end

        function testAllStationsLabeledWhenSkipIsOne(testCase)

            h_fig = figure('Visible', 'off');
            h_axes = axes(h_fig);
            d_axial_sum = [0 1 2 3 4];

            SetXTickLabels(h_axes, d_axial_sum, 5, 1, true)

            str_expected = string(1:5);
            testCase.verifyEqual(string(h_axes.XTickLabel'), str_expected, ...
                "Every station should be labeled when i_station_skip is 1.");
        end

        function testLabelsThinnedBySkip(testCase)

            h_fig = figure('Visible', 'off');
            h_axes = axes(h_fig);
            d_axial_sum = 0:5;

            SetXTickLabels(h_axes, d_axial_sum, 6, 2, true)

            str_expected = [" ", "2", " ", "4", " ", "6"];
            testCase.verifyEqual(string(h_axes.XTickLabel'), str_expected, ...
                "Labels were not thinned to every i_station_skip-th station.");
        end

        function testXLimitsHaveMargin(testCase)

            h_fig = figure('Visible', 'off');
            h_axes = axes(h_fig);
            d_axial_sum = [0 10];

            SetXTickLabels(h_axes, d_axial_sum, 2, 1, true)

            d_offset = d_axial_sum(end) * 0.05;
            testCase.verifyEqual(h_axes.XLim, ...
                [d_axial_sum(1)-d_offset d_axial_sum(end)+d_offset], ...
                "AbsTol", 1e-12, ...
                "XLim did not include the expected 5% margin.");
        end

        function testRejectsNonmonotonicStations(testCase)

            h_fig = figure('Visible', 'off');
            h_axes = axes(h_fig);
            d_axial_sum = [0 2 1 3];

            testCase.verifyError(...
                @() SetXTickLabels(h_axes, d_axial_sum, 4, 1, true), ...
                ?MException, ...
                "Nonmonotonic d_axial_sum should have raised an assertion.");
        end

    end

end
