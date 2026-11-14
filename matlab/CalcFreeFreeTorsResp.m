%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Copyright 2024 Robot Squirrel Productions.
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
% Eigenvector analysis of a single torsional model. It can run alone;
% however, it has been built to support the CalcForcedTorsResp.m
% function. This function also handles branched systems (usually gears). 
%
% To support these systems and keep a consistent model, this function
% collapses the branched system into a single system for parameters,
% including damping, for consumption by the CalcForcedTorsResp function.
%
% This function does not use the damping factors - it always returns the
% undamped free-free vibration response. This function does collapse the
% damping vectors for branched systems so they are included as input
% arguments.
%
% DEPENDENCIES
% This function requires the following toolboxe(s):
% - Control System Toolbox
%
% This function also requires calcPiecewiseMAC.m (Dynamical_Torsional),
% calcMAC.m (Modal Analysis / Library), and SetXTickLabels.m
% (Dynamical_Torsional) to be on the MATLAB path.
%
% EXAMPLE
% [h, d_eigvec, d_omega, h_mass_elastic] =...
%   CalcFreeFreeTorsResp(d_MoIp, d_kt, varargin)
%
% This is a more complete call that would be useful if you have gears in
% the system:
%
% INPUT
% d_MoIp - (REQUIRED, NUMERIC VECTOR) Vector of shaft rotational
%   inertia values (in-lbf-s^2).
% d_kt - (REQUIRED, NUMERIC VECTOR)  Vector of shaft torsional
%   stiffness (in-lbf/rad). The last element is always zero since this
%   represents internal stiffness. Set this to zero at the gear mesh
%   station to force infinite mesh stiffness solution.
% d_axial - (OPTIONAL, NUMERIC VECTOR) length between masses and stiffness
% i_station_skip - (OPTIONAL, INTEGER). Defaults to 1 which labels each
%   station. Describes the spacing between station labels on plots.
% y_max_tick_input - (OPTIONAL, NUMERIC). Defaults to -1. If greater than
%   zero this is the maximum tick label for the y-axis on the mass-elastic
%   diagram.
% d_kt_ext - (OPTIONAL_KEYED, NUMERIC) Vector of external stiffness
%   (in-lbf/rad). Default is zero.
% b_supr_degen (OPTIONAL_KEYED, LOGICAL). Defaults to true which
%   removes the degenerate mode from the calculated natural frequencies if
%   true. Set to false for systems with external stiffness to display all
%   modes.
% b_no_plots (OPTIONAL_KEYED, LOGICAL). Defaults to true. Determines if
%   plots are generated.
% str_plot_file (OPTIONAL_KEYED, CHAd_gear_ratio). Defaults to ''. Sets the
%   name for plots to be written to file.
% d_gear_ratio - (OPTIONAL_KEYED, NUMERIC). Defaults to and empty value, [].
%   Vector of gear ratios. Values should be -1 to indicate absence of gear.
% i_mode_max - (OPTIONAL_KEYED, NUMERIC). Defaults to 4. Number of modes to
%   plot, including the degenerate mode and independent of b_supr_degen
%   value.
% d_damp_int - (OPTIONAL_KEYED, NUMERIC) Vector of internal damping
%   (in-lbf-s/rad). Defaults to zero.
% d_damp_ext - (OPTIONAL_KEYED, NUMERIC) Vector of external damping
%   (in-lbf-s/rad). Defaults to zero.
% d_obs - (OPTIONAL_KEYED, NUMERIC) Vector of observational measurements
%   (1 = observed, otherwise not included in the "C" state space matrix.
%   Default is all ones (all variables observed). variables are ordered as:
%   (?1, ?2, ... ?n, ?dot1, ?dot2, ... ?dotn)
% b_supr_out - (OPTIONAL_KEYED, LOGICAL). Defaults to false. Determines if
%   intermediate matrices are displayed.
% d_u_MoIp (PARAMETER, POSITIVE SCALAR) - Uncertainty in the polar mass
%   moment of inertia calculation. This has the same units as d_MoIp
%   (absolute uncertainty)
% d_u_kt (PARAMETER, POSITIVE SCALAR ) - Uncertainty torsional stiffness
%   vector. The last element is always zero since this is uncertainty for
%   internal stiffnesses. This has the same units as d_kt (absolute
%   uncertainty)
% d_u_kt_ext (PARAMETER, POSITIVE SCALAR) - Uncertainty for the external
%   torsional stiffness vector. This has the same units as d_kt_ext 
%   (absolute uncertainty)
% i_n_sig_figs (PARAMETER, POSITIVE INT) - Defines the default number of 
%   significant figures for the axis labels; defaults to 2.
% b_plot_twist (PARAMETER, LOGICAL) - Determines if the ellipses with
%   arrows indicating twist are included in the plot. Defaults to true
%   (twist annotation is plotted).
%
% OUTPUT
% h - (MATLAB FIGURE HANDLE) Handle to mode shape plot
% d_mat_eig_sort - (NUMERIC MATRIX) - Matrix of top mode shapes (eigen 
%   vectors) where the rows correspond to station numbers and the columns
%   to mode numbers. If b_supr_degen has been set to true the matrix will
%   not includes degenerate mode. This should be false for systems coupled
%   to inertia ground.
% d_omega - (NUMERIC VECTOR) Vector with the natural frequency (CPM)
%   corresponding to the mode shape in d_eigvec. Naming convention follows
%   2529RS0011 to avoid naming collisions.
% h_mass_elastic - (MATLAB FIGURE HANDLE) Handle to mass elastic diagram
% d_MoIp - (NUMERIC VECTOR) Vector of shaft rotational inertias
%   (in-lb-s^2). These inertias are collapsed to account for branching in
%   geared systems.
% d_kt - (NUMERIC VECTOR) Vector of shaft torsional stiffness for the 
%   collapsed system. Values have units of (in-lbf/rad).
% d_kt - (NUMERIC VECTOR) Vector of shaft torsional stiffness for the 
%   collapsed system. Values have units of (in-lbf/rad).
% d_kt_ext - (NUMERIC VECTOR) Vector of external torsional stiffness for the 
%   collapsed system. Values have units of (in-lbf/rad).
% d_u_kt (POSITIVE SCALAR ) - Uncertainty torsional stiffness
%   vector, collapsed to account for the gears. This has the same units as 
%   d_kt (absolute uncertainty)
% d_u_kt_ext (POSITIVE SCALAR) - Uncertainty for the external 
%   torsional stiffness vector, collapsed to account for branching due to 
%   gears. This has the same units as d_kt_ext (absolute uncertainty)
% d_damp_int - (NUMERIC) Vector of internal damping. Values
%   have units of (in-lb-s/rad). This vector defaults to zero. This vector
%   is collapsed to account for branching in the system.
% d_damp_ext - (NUMERIC) Vector of external damping. The
%   values have units of (in-lb-s/rad).  This vector defaults to zero.
%   This vector is collapsed to account for branching in the system.
% d_obs - (NUMERIC) Vector of observational measurements
%   (1 = observed, otherwise 0. Subsequent function use these values to 
%   determine how to construct "C" state space matrix. Default is all ones 
%   (all variables observed). variables are ordered as:
%      (?1, ?2, ... ?n, ?dot1, ?dot2, ... ?dotn). 
%   This function collapses the d_obs vector to account for branching in 
%   the system.
% d_omega_delR_plot - ( NUMERIC VECTOR ) - Uncertainties for each natural
%   frequency in units of radians/second. This has the same number of 
%   elements as d_omega.
% d_mat_eig_sorted_delR - (NUMERIC MATRIX) - 3 dimensional matrix of top 
%   mode shapes (eigen vectors) for each perturbation steps where:
%   - the first index indicates the perturbation step
%   - the second index corresponds to station numbers 
%   - the last index corresponds to the mode numbers.
%   If b_supr_degen has been set to true the matrix will not includes
%   degenerate mode. This should be false for systems coupled to inertia
%   ground.
% d_mac_min - (NUMERIC VECTOR) Worst-case (minimum) piecewise MAC value
%   for each plotted mode, across all sequential perturbation cases
%   (stiffness, MoI, and external stiffness uncertainty, either side) on
%   both the driver and driven trains. Same length/order as d_omega.
%   Empty if b_no_plots is true.
% idx_max_seq - (NUMERIC VECTOR) This is the station who's uncertainty
%   created the lowest MAC stored in d_mac_min.
%
% B. Howard
% 2 Sep 2024
%
function [h_mode_shapes, mat_eig_plot, d_omega, h_mass_elastic, d_MoIp,...
    d_kt, d_kt_ext, d_u_kt, d_u_kt_ext,...
    d_damp_int, d_damp_ext, d_obs,...
    d_omega_delR_plot, d_mat_eig_sorted_delR,...
    d_mac_min, idx_max_seq] =...
    CalcFreeFreeTorsResp(...
    d_MoIp,...
    d_kt,...
    varargin...
    )

% Set the defaults
d_default_len = ones(size(d_MoIp));
i_default_station_skip = 1;
d_default_y_max_tick_input = -1;
d_default_kt = zeros(size(d_MoIp));
d_default_damp_int = zeros(size(d_MoIp));
d_default_damp_ext = zeros(size(d_MoIp));
d_default_obs = ones(1, 2*length(d_MoIp));

% Validation rules
validNonNegNum = @(x) assert(isnumeric(x) && all(x >= 0),...
    'Must be a positive numeric quantity');

% Instantiate the parser
p = inputParser;

% Define the inputs
addRequired(p, 'd_MoIp', @isvector);
addRequired(p, 'd_kt', @isvector);
addOptional(p, 'd_axial', d_default_len, @isvector)
addOptional(p, 'i_station_skip', i_default_station_skip, @isreal)
addOptional(p, 'y_max_tick_input', d_default_y_max_tick_input, @isreal)
addParameter(p, 'd_kt_ext', d_default_kt, @isvector)
addParameter(p, 'b_supr_degen', true, @islogical)
addParameter(p, 'b_no_plots', false, @islogical)
addParameter(p, 'str_plot_file', '', @ischar)
addParameter(p, 'd_gear_ratio', [], @isvector);
addParameter(p, 'i_mode_max', 4, @isnumeric);
addParameter(p, 'd_damp_int', d_default_damp_int, @isvector)
addParameter(p, 'd_damp_ext', d_default_damp_ext, @isvector)
addParameter(p, 'd_obs', d_default_obs, @isvector)
addParameter(p, 'b_supr_out', false, @islogical)
addParameter(p, 'd_u_MoIp', [], validNonNegNum);
addParameter(p, 'd_u_kt', [], validNonNegNum);
addParameter(p, 'd_u_kt_ext', [], validNonNegNum);
addParameter(p, 'i_n_sig_figs', 2, @isscalar)
addParameter(p, 'b_plot_twist', true, @islogical)

parse(p, d_MoIp, d_kt, varargin{:});

% Extract arguments
d_MoIp = p.Results.d_MoIp(:)';
d_kt = p.Results.d_kt(:)';
d_axial = p.Results.d_axial(:)';
i_station_skip = p.Results.i_station_skip;
y_max_tick_input = p.Results.y_max_tick_input;
d_kt_ext = p.Results.d_kt_ext;
b_supr_degen = p.Results.b_supr_degen;
b_no_plots = p.Results.b_no_plots;
str_plot_file = p.Results.str_plot_file;
d_gear_ratio = p.Results.d_gear_ratio(:)';
i_mode_max = p.Results.i_mode_max;
d_damp_int = p.Results.d_damp_int;
d_damp_ext = p.Results.d_damp_ext;
d_obs = p.Results.d_obs;
b_supr_out = p.Results.b_supr_out;
d_u_MoIp = p.Results.d_u_MoIp(:)';
d_u_kt = p.Results.d_u_kt(:)';
d_u_kt_ext = p.Results.d_u_kt_ext(:)';
i_n_sig_figs = p.Results.i_n_sig_figs;
b_plot_twist = p.Results.b_plot_twist;

% Validate toolboxes
assert( license('test', 'control_toolbox')==1,...
    'The Control System Toolbox must be licensed for this function to run')

% Default for output variables
d_mat_eig_sorted_delR = [];

% How many input nodes?
i_stat_nos = size( d_kt, 2 );

% Validate structure of the stiffnesses.
assert( abs(d_kt(end)) < 1e-15,...
    'last element of d_kt must be zero (internal stiffness)')

% Validate uncertainty vector sizes
assert( length(d_u_MoIp) == length(d_u_kt),...
    'd_u_MoIp must have the same number of elements as d_u_kt')

% Validate stiffness uncertainty vector structure
if( ~isempty(d_u_kt))

    assert( abs(d_u_kt(end)) < 1e-15,...
        'last element of d_u_kt must be zero (internal stiffness uncertainty)')
end

% Validate input vector structure and set the number of stations.
i_seq_steps = 0;
if ( ~isempty(d_u_MoIp) )

    assert( length(d_u_MoIp) == i_stat_nos,...
        'd_u_MoIp must have the same number of elements as station numbers')
    assert( length(d_u_kt) == i_stat_nos,...
        'd_u_kt must have the same number of elements as d_kt')
    
    % Because models may not always have external stiffness, the user can
    % skip the uncertainty for external stiffness
    if( isempty(d_u_kt_ext))
        d_u_kt_ext = zeros(size(d_u_MoIp));
    end

    % Validate the lengths
    assert( length(d_u_kt_ext) == i_stat_nos,...
        'd_u_kt_ext must have the same number of elements as d_kt_ext')
    
    % Save off the number of steps
    i_seq_steps = length(d_u_kt);

end

% Handle the gear ratio vector, then process for gears
if length(d_gear_ratio) < 1
    d_gear_ratio = ones(size(d_kt)) * -1;
end

% Scaling factor for the inertia symbols
d_scale_fact_inert = 5;

% Does the system have a gear?
b_gear_present = false;
[~, idx_gear] = find(d_gear_ratio>0);
assert(length(idx_gear) <= 1,...
    'More than one gear found. Code only supports one gearset.')
if ( idx_gear > 0 )
    b_gear_present = true;
else
    % used for the plotting functions
    idx_gear = i_stat_nos;
end

% Save off the vectors, used later in the mass-elastic diagram
d_kt_inp = d_kt;
d_MoIp_inp = d_MoIp;

% Restructure the vectors to handle the gear
if b_gear_present

    % Extract the gear ratio
    r = d_gear_ratio(idx_gear);

    % Case I - Treat gear as infinitely stiff, collapse branched system to
    % a single system
    if d_kt(idx_gear) <= 0

        % Consolidate the gear set into a single node
        d_kt(idx_gear) = d_kt(idx_gear) + d_kt(idx_gear+1) / (r^2);

        % Collapse the rest of the string
        for idx = (idx_gear+1):(i_stat_nos-1)
            
            % Calculate reflected properties
            d_kt(idx) = d_kt(idx+1)  / (r^2);
            d_MoIp(idx) = d_MoIp(idx+1)  / (r^2);
            d_kt_ext(idx) = d_kt_ext(idx + 1) / (r^2);
            % TODO: Investigate prior art for handling reflected damping
            d_damp_int(idx) = d_damp_int(idx + 1) / (r^2);
            d_damp_ext(idx) = d_damp_ext(idx + 1) / (r^2);

            % Revise station numbers
            d_axial(idx) = d_axial(idx+1);
            d_obs(idx) = d_obs(idx+1);
            d_obs(idx+i_stat_nos) = d_obs(idx+1+i_stat_nos);

            % Do the uncertainties need to be adjusted?
            if ( i_seq_steps > 0 )
                d_u_MoIp(idx) = d_u_MoIp(idx + 1) / (r^2);
                d_u_kt(idx) = d_u_kt(idx + 1) / (r^2);
                d_u_kt_ext(idx) = d_u_kt_ext(idx + 1) / (r^2);
            end

        end

        % remove the end points
        d_kt(end) = [];
        d_MoIp(end) = [];
        d_axial(end) = [];
        d_kt_ext(end) = [];
        d_damp_int(end) = [];
        d_damp_ext(end) = [];
        d_obs(i_stat_nos) = [];
        d_obs(end) = [];

        % Do the uncertainties need to be adjusted?
        if ( i_seq_steps > 0 )
            d_u_MoIp(end) = [];
            d_u_kt(end) = [];
            d_u_kt_ext(end) = [];
            i_seq_steps = ( i_seq_steps - 1);
        end

        % Case II - Gear stiffness is present, do not collapse the system
    else

        % Calculate reflected inertias
        for idx = (idx_gear+1):i_stat_nos
            d_kt(idx) = d_kt(idx)  / (r^2);
            d_MoIp(idx) = d_MoIp(idx)  / (r^2);
            d_kt_ext(idx) = d_kt_ext(idx) / (r^2);
            % TODO: Prior art for handling reflected damping
            d_damp_int(idx) = d_damp_int(idx) / (r^2);
            d_damp_ext(idx) = d_damp_ext(idx) / (r^2);

            % Do the uncertainties need to be adjusted?
            if ( i_seq_steps > 0 )
                d_u_MoIp(idx) = d_u_MoIp(idx) / (r^2);
                d_u_kt(idx) = d_u_kt(idx) / (r^2);
                d_u_kt_ext(idx) = d_u_kt_ext(idx) / (r^2);
            end

            % Needed for plots later
            d_MoIp_inp(idx+1) = d_MoIp_inp(idx);
            d_obs(idx+i_stat_nos) = d_obs(idx+i_stat_nos);
        end

    end
end

% New length (station numbers)
i_stat_nos = size( d_kt, 2 );

% Generate cumulative length
d_axial_sum = cumsum(d_axial);

% Harmonize units. 
% Polar mass moment has units of in-lb-s^2 and converted to m-N-s^2 for 
% display. Constants from 2529RS0019, "Modeling Torsional Systems"
d_MoIp_convert = (1129848290276167/10000000000000000);
d_MoIp_si = d_MoIp * d_MoIp_convert;
d_MoIp_in_si = d_MoIp_inp * d_MoIp_convert;

% Stiffness conversion. Input units are (in-lb/rad), convert to N-m/rad
% Constants from 2529RS0019, "Modeling Torsional Systems"
d_kt_convert = (1129848290276167/10000000000000000);
d_kt_in_si = d_kt_inp * d_kt_convert;


%%
% Define array from equations of motion.
d_A = FormA(d_MoIp, d_kt, d_kt_ext, i_stat_nos, b_supr_out);

%%
% Calculate the eigen values and eigen vectors.
[mat_eigen, d] = eig(d_A);

% Calculate the frequencies
d_omega = sqrt( diag(-d) );

% Sort the frequencies
[d_omega_sorted, idx_sorted] = sort(d_omega);

% Sort the mode shapes
d_mat_eig_sort = mat_eigen(:, idx_sorted);
% clear idx_sorted

%%
% Perform the sequential perturbation for uncertainty analysis
d_omega_delR = zeros( i_stat_nos, 1 );
mat_eig_pert_sorted_stiff_pos =...
    zeros( i_seq_steps, i_stat_nos, i_stat_nos);
mat_eig_pert_sorted_stiff_neg =...
    zeros( i_seq_steps, i_stat_nos, i_stat_nos);
mat_eig_pert_sorted_MoI_pos =...
    zeros( i_seq_steps, i_stat_nos, i_stat_nos);
mat_eig_pert_sorted_MoI_neg =...
    zeros( i_seq_steps, i_stat_nos, i_stat_nos);
mat_eig_pert_sorted_ext_pos =...
    zeros( i_seq_steps, i_stat_nos, i_stat_nos);
mat_eig_pert_sorted_ext_neg =...
    zeros( i_seq_steps, i_stat_nos, i_stat_nos);
for idx_pert = 1:i_seq_steps

    %----------------------------------------------------------------------
    %----------------------------------------------------------------------
    % Stiffness uncertainty
    d_kt_pert = d_kt;
    d_kt_pert(idx_pert) = ( d_kt_pert(idx_pert) + d_u_kt(idx_pert));
    [mat_eig_pert_sorted_stiff_pos(idx_pert, :, :), d_delR_plus] =...
        calcPerturbedMode(d_MoIp, d_kt_pert, d_kt_ext, i_stat_nos,...
        d_omega_sorted, b_supr_out, 'Stiffness positive side');

    d_kt_pert = d_kt;
    d_kt_pert(idx_pert) = ( d_kt_pert(idx_pert) - d_u_kt(idx_pert));
    [mat_eig_pert_sorted_stiff_neg(idx_pert, :, :), d_delR_neg] =...
        calcPerturbedMode(d_MoIp, d_kt_pert, d_kt_ext, i_stat_nos,...
        d_omega_sorted, b_supr_out, 'Stiffness negative side');

    % Accumulate the difference
    d_omega_delR = d_omega_delR +...
        ( ( abs(d_delR_plus) + abs(d_delR_neg) ) / 2.0 ).^2;

    %----------------------------------------------------------------------
    %----------------------------------------------------------------------
    % Polar mass moment of inertia uncertainty
    d_MoIp_pert = d_MoIp;
    d_MoIp_pert(idx_pert) = ( d_MoIp_pert(idx_pert) + d_u_MoIp(idx_pert));
    [mat_eig_pert_sorted_MoI_pos(idx_pert, :, :), d_delR_plus] =...
        calcPerturbedMode(d_MoIp_pert, d_kt, d_kt_ext, i_stat_nos,...
        d_omega_sorted, b_supr_out, 'MoI positive side');

    d_MoIp_pert = d_MoIp;
    d_MoIp_pert(idx_pert) = ( d_MoIp_pert(idx_pert) - d_u_MoIp(idx_pert));
    [mat_eig_pert_sorted_MoI_neg(idx_pert, :, :), d_delR_neg] =...
        calcPerturbedMode(d_MoIp_pert, d_kt, d_kt_ext, i_stat_nos,...
        d_omega_sorted, b_supr_out, 'MoI negative side');

    % Accumulate the difference
    d_omega_delR = d_omega_delR +...
        ( ( abs(d_delR_plus) + abs(d_delR_neg) ) / 2.0 ).^2;


    %----------------------------------------------------------------------
    %----------------------------------------------------------------------
    % External stiffness uncertainty
    d_kt_ext_pert = d_kt_ext;
    d_kt_ext_pert(idx_pert) = ( d_kt_ext_pert(idx_pert) +...
        d_u_kt_ext(idx_pert));
    [mat_eig_pert_sorted_ext_pos(idx_pert, :, :), d_delR_plus] =...
        calcPerturbedMode(d_MoIp, d_kt, d_kt_ext_pert,...
        i_stat_nos, d_omega_sorted, b_supr_out,...
        'External stiffness positive side');

    d_kt_ext_pert = d_kt_ext;
    d_kt_ext_pert(idx_pert) = ( d_kt_ext_pert(idx_pert) -...
        d_u_kt_ext(idx_pert));
    [mat_eig_pert_sorted_ext_neg(idx_pert, :, :), d_delR_neg] =...
        calcPerturbedMode(d_MoIp, d_kt, d_kt_ext_pert,...
        i_stat_nos, d_omega_sorted, b_supr_out,...
        'External stiffness negative side');

    % Accumulate the difference
    d_omega_delR = d_omega_delR +...
        ( ( abs(d_delR_plus) + abs(d_delR_neg) ) / 2.0 ).^2;    
end

% Finally, take the square root of the sum of squares
d_omega_delR = ( d_omega_delR .^ 0.5 );

%%
% Display the system
if( ~b_supr_out)
    disp('A matrix'); disp(d_A)
    disp('Eigenvalues'); disp(diag(d)')
    disp('Eigenvectors (each column is an eigenvector)'); disp(mat_eigen)
    disp('Frequencies, d_omega'); disp(d_omega);
    disp('d'); disp(d)
    disp('d_omega_sorted'); disp(d_omega_sorted)
end

% Select the lowest modes for display
if( i_stat_nos > i_mode_max )

    % Select modes to plot
    d_omega_plot = d_omega_sorted(1:i_mode_max);
    d_omega_delR_plot = d_omega_delR(1:i_mode_max);
    i_num_modes = i_mode_max;

else
    
    % Display all modes
    d_omega_plot = d_omega_sorted;
    d_omega_delR_plot = d_omega_delR;
    i_num_modes = i_stat_nos;

end

% Initialize storage buffers
mat_eig_plot = zeros(i_stat_nos, i_num_modes);
mat_eig_pert_sorted_stiff_pos_plot  = zeros(...
    size(...
    mat_eig_pert_sorted_stiff_pos...
    )...
    );
mat_eig_pert_sorted_stiff_neg_plot  = zeros(...
    size(...
    mat_eig_pert_sorted_stiff_neg...
    )...
    );
mat_eig_pert_sorted_MoI_pos_plot  = zeros(...
    size(...
    mat_eig_pert_sorted_MoI_pos...
    )...
    );
mat_eig_pert_sorted_MoI_neg_plot  = zeros(...
    size(...
    mat_eig_pert_sorted_MoI_neg...
    )...
    );
mat_eig_pert_sorted_ext_pos_plot  = zeros(...
    size(...
    mat_eig_pert_sorted_ext_pos...
    )...
    );
mat_eig_pert_sorted_ext_neg_plot  = zeros(...
    size(...
    mat_eig_pert_sorted_ext_neg...
    )...
    );
% Scale for MAC and plotting
for idx_mode = (1:i_num_modes)

    % To normalize for plots the code follows the convention
    % outlined in API RP 684:
    % "The system rotor mode shape for each natural frequency is a
    % plot of relative angular deflection versus axial distance
    % along the coupled rotors. These plots are typically
    % normalized to unity based on the location of maximum angular
    % deflection."
    mat_eig_plot(:, idx_mode) = (...
        d_mat_eig_sort(:, idx_mode) ./...
        max(abs(d_mat_eig_sort(:, idx_mode)))...
        );
    % If needed, create the normalized mode shapes for the perturbation
    % models.
    for idx_pert_mode = 1:i_seq_steps

        % Positive stiffness 
        mat_eig_pert_sorted_stiff_pos_plot(idx_pert_mode,:, idx_mode) = (...
            mat_eig_pert_sorted_stiff_pos(idx_pert_mode,:, idx_mode) ./...
            max(abs(mat_eig_pert_sorted_stiff_pos(idx_pert_mode,:, idx_mode)))...
            );

        % Negative stiffness 
        mat_eig_pert_sorted_stiff_neg_plot(idx_pert_mode,:, idx_mode) = (...
            mat_eig_pert_sorted_stiff_neg(idx_pert_mode,:, idx_mode) ./...
            max(abs(mat_eig_pert_sorted_stiff_neg(idx_pert_mode,:, idx_mode)))...
            );

        % Positive MoI
        mat_eig_pert_sorted_MoI_pos_plot(idx_pert_mode,:, idx_mode) = (...
            mat_eig_pert_sorted_MoI_pos(idx_pert_mode,:, idx_mode) ./...
            max(abs(mat_eig_pert_sorted_MoI_pos(idx_pert_mode,:, idx_mode)))...
            );

        % Negative MoI
        mat_eig_pert_sorted_MoI_neg_plot(idx_pert_mode,:, idx_mode) = (...
            mat_eig_pert_sorted_MoI_neg(idx_pert_mode,:, idx_mode) ./...
            max(abs(mat_eig_pert_sorted_MoI_neg(idx_pert_mode,:, idx_mode)))...
            );

        % Positive external stiffness
        mat_eig_pert_sorted_ext_pos_plot(idx_pert_mode,:, idx_mode) = (...
            mat_eig_pert_sorted_ext_pos(idx_pert_mode,:, idx_mode) ./...
            max(abs(mat_eig_pert_sorted_ext_pos(idx_pert_mode,:, idx_mode)))...
            );

        % Negative external stiffness
        mat_eig_pert_sorted_ext_neg_plot(idx_pert_mode,:, idx_mode) = (...
            mat_eig_pert_sorted_ext_neg(idx_pert_mode,:, idx_mode) ./...
            max(abs(mat_eig_pert_sorted_ext_neg(idx_pert_mode,:, idx_mode)))...
            );

    end

    % Garbage collect
    clear idx_pert_mode

end

% Remove the degenerate row
if b_supr_degen
    mat_eig_plot(:,1) = [];
    mat_eig_pert_sorted_stiff_pos_plot (:, :, 1)= [];
    mat_eig_pert_sorted_stiff_neg_plot (:, :, 1)= [];
    mat_eig_pert_sorted_MoI_pos_plot (:, :, 1)= [];
    mat_eig_pert_sorted_MoI_neg_plot (:, :, 1)= [];
    mat_eig_pert_sorted_ext_pos_plot (:, :, 1)= [];
    mat_eig_pert_sorted_ext_neg_plot (:, :, 1)= [];
    clear idx_pert_mode
    d_omega_plot(1) = [];
    d_omega_delR_plot(1) = [];
    i_num_modes = i_num_modes-1;
end

% Aggregate the perturbation steps. 
d_mat_eig_sorted_delR = cat(1,...
    mat_eig_pert_sorted_stiff_pos_plot,...
    mat_eig_pert_sorted_stiff_neg_plot,...
    mat_eig_pert_sorted_MoI_pos_plot,...
    mat_eig_pert_sorted_MoI_neg_plot,...
    mat_eig_pert_sorted_ext_pos_plot,...
    mat_eig_pert_sorted_ext_neg_plot...
    );

% Just output the required modes, but in CPM
d_omega = d_omega_plot.*30/pi;

%%
% Plot the mass-elastic schematic and station numbers
h_mass_elastic = [];

% Branch if plots desired
if ~b_no_plots

    % Instantiate the plot
    h_mass_elastic = figure('Name', 'Schematic',...
        'position',[1 1 1000 600]);
    i_panes = 20;

    % Setup the plotting limits
    y_max = round(max(d_MoIp_si)*1.1, 2, 'Significant');
    if y_max < 1e-5
        y_max = max(d_MoIp_si)*1.1;
    end
    y_max_tick = y_max_tick_input;
    if (y_max_tick_input <= 0)
        y_max_tick = round(y_max/10)*10;
    end
    if y_max_tick < 1e-5
        y_max_tick = max(d_MoIp_si);
    end
    ytick_spaced = linspace(-y_max_tick, y_max_tick, 5);

    % USCS units. Bit of code to shift to kin-lbf
    y_max_USCS = y_max/d_MoIp_convert;
    str_prefix_polar_mass_USCS = '';
    d_scale = 1.0;
    if y_max_USCS > 1e4
        d_scale = 1/1e3;
        y_max_USCS = y_max_USCS*d_scale;
        str_prefix_polar_mass_USCS = 'k';
    end

    % Set USCS ticks
    ytick_spaced_USCS = linspace(-d_scale*y_max_tick/d_MoIp_convert,...
        d_scale*y_max_tick/d_MoIp_convert, 5);

    % Station numbers
    d_offset = d_axial_sum(end)*0.05;

    % Secondary left axis
    subplot(2,i_panes,1);
    ax = gca;
    ax.YColor = 'k';
    ax.XColor = 'none';
    ylabel({'Polar Mass Moment of Inertia'...
        ['\bfI\rm_p, (' str_prefix_polar_mass_USCS 'in-lb-s^2)']})

    % Make room for the driven string
    if (b_gear_present)
        ylim([-2*y_max_USCS 2*y_max_USCS])
    else
        ylim([-y_max_USCS y_max_USCS])
    end

    % Revision, 12 Aug 2026
    set(gca, ...
        'YTick', ytick_spaced_USCS, ...
        'YTickLabel',...
        FormatSigFigs(ytick_spaced_USCS, i_n_sig_figs)...
        );

    % Main plot
    subplot(2,i_panes,[ 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18]);

    % Polar mass moment of inertia
    yyaxis left
    ax = gca;
    ax.YColor = 'k';

    % Grid and keep previously plotted data points
    hold on
    grid on

    % Setup the scale factor for the dots on the end of inertial elements
    i_marker_range = [2 6];
    d_inertias = [min(d_MoIp_in_si) max(d_MoIp_in_si)];
    d_coeff = polyfit(d_inertias, i_marker_range, 1);

    % Plot the driver string starting with points on top
    d_axial_plot = d_axial_sum(1:idx_gear-1);
    d_MoIp_plot = d_MoIp_si(1:idx_gear-1);
    for idx = 1:length(d_axial_plot)

        % Set marker size
        d_mkr_size = (...
            d_scale_fact_inert * polyval(d_coeff, d_MoIp_plot(idx))...
            );

        % Upper point
        plot(d_axial_plot(idx), +d_MoIp_plot(idx), '.k',...
            'MarkerSize', d_mkr_size...
            ); 

        % Lower point
        plot(d_axial_plot(idx), -d_MoIp_plot(idx), '.k',...
            'MarkerSize', d_mkr_size...
            );       
        
        % Connecting line for inertia masses
        plot(...
            [d_axial_plot(idx) d_axial_plot(idx)],...
            [+d_MoIp_plot(idx) -d_MoIp_plot(idx)],...
            '-k'...
            )

    end

    % Plot the driven string
    if (b_gear_present)

        % Driver gear inertia using the input values
        % Set marker size
        d_MoIp_plot = d_MoIp_in_si(idx_gear);
        d_mkr_size = (...
            d_scale_fact_inert * polyval(d_coeff, d_MoIp_plot)...
            );

        % Upper point
        plot(d_axial_sum(idx_gear), +d_MoIp_plot, '.k',...
            'MarkerSize', d_mkr_size...
            ); 

        % Lower point
        plot(d_axial_sum(idx_gear), -d_MoIp_plot, '.k',...
            'MarkerSize', d_mkr_size...
            );    

        % Connecting line for inertia masses
        plot(...
            [d_axial_sum(idx_gear) d_axial_sum(idx_gear)],...
            [+d_MoIp_plot -d_MoIp_plot],...
            '-k'...
            )

        % Plot the driven string starting with the line connecting the
        % driven gear to the first inertia
        plot(d_axial_sum(idx_gear:(idx_gear+1)),...
            -y_max*ones(size(d_axial_sum(idx_gear:(idx_gear+1)))), '-k')


        % Plot the gear driven train
        d_axial_plot = d_axial_sum(idx_gear:end);
        for idx = 0:(length(d_axial_plot)-1)

            % Set marker size
            d_MoIp_plot = d_MoIp_in_si(idx_gear+1+idx);
            d_mkr_size = (...
                d_scale_fact_inert * polyval(d_coeff, d_MoIp_plot)...
                );

            plot(d_axial_sum(idx_gear+idx), d_MoIp_plot - y_max,...
                '.k', 'MarkerSize', d_mkr_size);
            plot(d_axial_sum(idx_gear+idx), -d_MoIp_plot - y_max,...
                '.k', 'MarkerSize', d_mkr_size);

        end

        % Vertical lines for the driven string inertial elements
        nConnect = length(d_axial_sum(idx_gear:end));
        for idx = idx_gear:((nConnect+idx_gear)-1)
            plot( [d_axial_sum(idx) d_axial_sum(idx)],...
                [-y_max -y_max+d_MoIp_in_si(idx+1)], '-k')
            plot( [d_axial_sum(idx) d_axial_sum(idx)],...
                [-y_max -y_max-d_MoIp_in_si(idx+1)], '-k')
        end

        % Connector between driver and driven string
        plot( [d_axial_sum(idx_gear) d_axial_sum(idx_gear)],...
            [-y_max 0], '-.k')

    else

        % Closed dots for the MoIs
        plot(d_axial_sum(idx_gear), +d_MoIp_si(idx_gear), '.k',...
            'MarkerSize', d_mkr_size...
            ); 

        plot(d_axial_sum(idx_gear), -d_MoIp_si(idx_gear), '.k',...
            'MarkerSize', d_mkr_size...
            );  

        % Connecting line
        plot(...
            [d_axial_sum(idx_gear) d_axial_sum(idx_gear)],...
            [+d_MoIp_si(idx_gear) -d_MoIp_si(idx_gear)],...
            '-k'...
            )        
    end

    ylabel('\bfI\rm_p, (m-N-s^2)')
    if (b_gear_present)
        ylim([-2*y_max 2*y_max])
    else
        ylim([-y_max y_max])
    end

    % Revised, 12 Aug 2026
    % Was fixed, but that did not work for small values so it now scales
    % the label format to the value magnitude.
    set(gca, ...
        'YTick', ytick_spaced, ...
        'YTickLabel',...
        FormatSigFigs(ytick_spaced, i_n_sig_figs)...
        );

    ylimfinal = ylim;    
    yyaxis right

    % Skipping the mesh stiffness
    dTempK = d_kt(idx_gear);
    if( d_kt(idx_gear)>0)
        d_kt_in_si(idx_gear) = 0;
        d_kt(idx_gear)=0;
    end

    % Set maximum limits
    d_exp = round(log10(max(d_kt_in_si)));
    y_max_K = round(2*max(d_kt_in_si)/10^d_exp)*10^d_exp;

    % Create the rotor springs. The last d_kt element is unused padding
    % (no station lies beyond the last one to draw a spring to), so the
    % loop stops one short of length(d_kt).
    for idx = 1:(length(d_kt)-1)

        if d_kt(idx)>0
            
            d_x_bar = ( d_axial_sum(idx+1) - d_axial_sum(idx) ) / 2;
            d_y_rect = d_kt_in_si(idx);
            i_spring_elements = 7;
            d_x_start = d_axial_sum(idx)+d_x_bar*0.5;
            x_coords = linspace(0,d_x_bar,i_spring_elements);
            x_coords(1) = (x_coords(2) - x_coords(1))/2;
            x_coords(end) = x_coords(end) - x_coords(1);
            x_coords = x_coords + d_x_start ;
            ax = gca;
            ax.ColorOrderIndex = 1;
            hold on
            dKoffset = 0;
            if (idx >= idx_gear && b_gear_present)
                dKoffset = (y_max*(y_max_K/max(ylimfinal)));
            end
            plot([d_axial_sum(idx) x_coords(1)], [0 0]-dKoffset, '-k')
            plot(x_coords,...
                [0 d_y_rect -d_y_rect d_y_rect -d_y_rect d_y_rect 0]-dKoffset, '-k',...
                'LineWidth',0.8)
            plot([x_coords(end) d_axial_sum(idx + 1) ], [0 0]-dKoffset, '-k')
        end
    end
    d_kt(idx_gear) = dTempK;

    ax = gca;
    ax.YColor = 'k';
    ylabel('\bfk\rm, (m-N/rad)')
    ylim([-y_max_K y_max_K])
    ytick_spaced_K = linspace(-y_max_K , y_max_K , 5);
    % Revision, 11 Aug 2026
    % Moving away from fixed formatting structures
    set(gca, ...
        'YTick', ytick_spaced_K, ...
        'YTickLabel',...
        FormatSigFigs(ytick_spaced_K, i_n_sig_figs)...
        );    
    % set(gca,'YTick',ytick_spaced_K);

    % Label the x-axis and ticks
    SetXTickLabels(gca, d_axial_sum, i_stat_nos, i_station_skip, b_supr_out)
    xlim([0-d_offset d_axial_sum(end)+d_offset]);

    % Schematic title
    title('Lumped Parameter Model Schematic')

    % Secondary right axis
    subplot(2,i_panes,i_panes);
    yyaxis left
    ax = gca;
    ax.YColor = 'none';
    yyaxis right
    ax = gca;
    ax.YColor = 'k';
    ax.XColor = 'none';
    ylabel({'\bfk\rm, (in-lb/rad)' 'Stiffness'})
    ylim([-y_max_K/d_kt_convert y_max_K/d_kt_convert])
    set(gca,'YTick', ( ytick_spaced_K / d_kt_convert ) );
    
    % Revision, 11 Aug 2026
    % Moving away from fixed formatting structures
    set(gca, ...
        'YTick', ytick_spaced_K/d_kt_convert, ...
        'YTickLabel',...
        FormatSigFigs(ytick_spaced_K/d_kt_convert, i_n_sig_figs)...
        );
    set(gca,'color','none')

    % Create the plot for the schematic
    subplot(2,i_panes,[ 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38]);

    L_rotor = [0 d_axial_sum];
    d_dia = d_MoIp_inp.^0.25;
    d_dia = d_dia/max(d_dia);
    d_dia = [d_dia d_dia(end)];

    % Create the upper portion of the driven normalized diameter
    stairs(...
        L_rotor(1:idx_gear+1),...
        [d_dia(1:idx_gear) d_dia(idx_gear)], ...
        'k'...
        )
    hold on
    grid on
    stem(...
        L_rotor(1:idx_gear+1),...
        [d_dia(1:idx_gear) d_dia(idx_gear)],...
        'k',...
        'Marker','none'...
        )
    
    % Create the lower portion of the driven normalized diameter
    stairs(...
        L_rotor(1:idx_gear+1),...
        -[d_dia(1:idx_gear) d_dia(idx_gear)],...
        'k'...
        )
    stem(...
        L_rotor(1:idx_gear+1),...
        -[d_dia(1:idx_gear) d_dia(idx_gear)],...
        'k',...
        'Marker','none'...
        )    

    % Handle the gear
    if (b_gear_present)

        % Horizontal line segments
        stairs(L_rotor(idx_gear:end), d_dia(idx_gear+1:end) - 2, 'k')
        stairs(L_rotor(idx_gear:end), -d_dia(idx_gear+1:end) - 2, 'k')

        % Vertical lines for the driven string
        nConnect = length(d_axial_sum(idx_gear:end));
        for idx = idx_gear:(nConnect+idx_gear)
            plot( [L_rotor(idx) L_rotor(idx)],...
                [-2 -2+d_dia(idx+1)], '-k')
            plot( [L_rotor(idx) L_rotor(idx)],...
                [-2 -2-d_dia(idx+1)], '-k')
        end
    end

    % Label the x-axis and ticks
    SetXTickLabels(gca, d_axial_sum, i_stat_nos, i_station_skip, b_supr_out)
    xlim([0-d_offset d_axial_sum(end)+d_offset]);


    % y-axis limits and labels
    ylim([ -1.1 1.1])
    if( b_gear_present )
        ylim([ -3.1 1.1])
    end
    ylabel('Normalized Equivalent Diameter')

    title('Normalized Equivalent Diameter Schematic')

    if length(str_plot_file) > 1
        set(h_mass_elastic, 'PaperOrientation', 'portrait');
        set(h_mass_elastic,'PaperUnits','normalized');
        set(h_mass_elastic,'PaperPosition', [0 0 0.8 0.5]);
        saveas(h_mass_elastic, [str_plot_file '_mass_elastic'], 'pdf')
        saveas(h_mass_elastic, [str_plot_file '_mass_elastic'], 'png')
    end

end

%%
% Plot the mode shapes
if ~b_no_plots

    % Define the line thickness for the mode shape
    d_mode_line_thk = 2.0;
    d_mode_marker_size = 12;
    
    % Define the default number of ellipses
    i_n_ellipses = 13;

    % Define the sliding-window width (in stations) used for the
    % piecewise MAC calculation below.
    i_mac_window_len = 3;

    % Instantiate the figure
    h_mode_shapes = figure('Name', 'Mode Shape', 'position',[1 1 1000 600]);

    % Twist-ellipse drawing is deferred to a second pass (see below) that
    % runs only after every subplot has been created and populated. This
    % is required because MATLAB's stacked-subplot auto-layout continues
    % to resize each subplot's InnerPosition as later subplots are added,
    % so scaling the ellipses/arrows mid-loop bakes in a stale pixel
    % ratio that grows more wrong as more modes (subplots) are added.
    c_twist_axes = cell(i_num_modes, 1);
    c_twist_x = cell(i_num_modes, 1);
    c_twist_y = cell(i_num_modes, 1);
    c_twist_x_gear = cell(i_num_modes, 1);
    c_twist_y_gear = cell(i_num_modes, 1);

    % Zero-crossing arrow drawing is deferred for the same reason (see
    % comment above).
    c_zero_axes = cell(i_num_modes, 1);
    c_zero_x_driver = cell(i_num_modes, 1);
    c_zero_x_gear = cell(i_num_modes, 1);

    % Define the buffers for the MAC calculations
    d_mac_min = ones(i_num_modes,1);
    idx_max_seq = ( -1 * ones(i_num_modes,1));

    % Iterate over the modes and create the plot
    for idx_mode=1:i_num_modes

        % Create the plot and put the mode outline on the plot
        subplot(...
            i_num_modes,...
            1,...
            idx_mode...
            )

        % Capture the axes for this mode's subplot. This must be
        % refreshed every iteration (not just the first) so the twist
        % ellipses scale against and draw into the correct pane.
        h_axes = gca;

        % Extract the values used to create the plot
        d_x = d_axial_sum(1:idx_gear);
        d_y = mat_eig_plot(1:idx_gear,idx_mode);
        assert( length(d_x) == length(d_y),...
            'Must have the same number of points in the axial and eigenvector')
        
        % Set the grid and hold the plot
        hold on
        grid on
        box on

        % Label the x-axis and ticks (sets the gca so the ellipses look
        % correctly scaled).
        SetXTickLabels(...
            h_axes,...
            d_axial_sum,...
            i_stat_nos,...
            i_station_skip,...
            b_supr_out)

        % Label the y-axis and set limits (sets the gca so the ellipses are
        % correctly scaled).
        ylabel('Mode amplitude');
        ylim([-1.1 1.1])
        set(gca, 'ytick', -1:0.5:1);

        % Plot the perturbation model mode shapes (stiffness, MoI, and
        % external stiffness uncertainty, both sides), tracking the
        % running worst-case (bad actor) MAC for this mode across all six
        % perturbation sets.
        [d_mac_min(idx_mode), idx_max_seq(idx_mode)] = plotPerturbedModeSet(...
            d_x, d_y, mat_eig_pert_sorted_stiff_pos_plot, 1:idx_gear,...
            idx_mode, i_seq_steps, i_mac_window_len, d_mode_line_thk, 0.0,...
            d_mac_min(idx_mode), idx_max_seq(idx_mode));

        [d_mac_min(idx_mode), idx_max_seq(idx_mode)] = plotPerturbedModeSet(...
            d_x, d_y, mat_eig_pert_sorted_stiff_neg_plot, 1:idx_gear,...
            idx_mode, i_seq_steps, i_mac_window_len, d_mode_line_thk, 0.0,...
            d_mac_min(idx_mode), idx_max_seq(idx_mode));

        [d_mac_min(idx_mode), idx_max_seq(idx_mode)] = plotPerturbedModeSet(...
            d_x, d_y, mat_eig_pert_sorted_MoI_pos_plot, 1:idx_gear,...
            idx_mode, i_seq_steps, i_mac_window_len, d_mode_line_thk, 0.0,...
            d_mac_min(idx_mode), idx_max_seq(idx_mode));

        [d_mac_min(idx_mode), idx_max_seq(idx_mode)] = plotPerturbedModeSet(...
            d_x, d_y, mat_eig_pert_sorted_MoI_neg_plot, 1:idx_gear,...
            idx_mode, i_seq_steps, i_mac_window_len, d_mode_line_thk, 0.0,...
            d_mac_min(idx_mode), idx_max_seq(idx_mode));

        [d_mac_min(idx_mode), idx_max_seq(idx_mode)] = plotPerturbedModeSet(...
            d_x, d_y, mat_eig_pert_sorted_ext_pos_plot, 1:idx_gear,...
            idx_mode, i_seq_steps, i_mac_window_len, d_mode_line_thk, 0.0,...
            d_mac_min(idx_mode), idx_max_seq(idx_mode));

        [d_mac_min(idx_mode), idx_max_seq(idx_mode)] = plotPerturbedModeSet(...
            d_x, d_y, mat_eig_pert_sorted_ext_neg_plot, 1:idx_gear,...
            idx_mode, i_seq_steps, i_mac_window_len, d_mode_line_thk, 0.0,...
            d_mac_min(idx_mode), idx_max_seq(idx_mode));

        % Locate the approximate zero crossings. Stored for the deferred
        % second-pass arrow drawing (see comment above) so the axes
        % InnerPosition reflects the final subplot layout.
        c_zero_axes{idx_mode} = h_axes;
        c_zero_x_driver{idx_mode} = calcZeroCrossings(d_x, d_y);

        % Plot the dots at the stations
        plot(...
            d_x,...
            d_y,...
            '.k',...
            'MarkerSize', d_mode_marker_size...
            );

        % Lastly, the dark connecting line should be on top 
        % Center of the mode shape
        plot(...
            d_x,...
            d_y,...
            'k',...
            'LineWidth', d_mode_line_thk...
            );

        % Driven string
        if( b_gear_present )

            % Extract the values used to create the plot
            d_x_gear = d_axial_sum(idx_gear:end);
            d_y_gear = ( mat_eig_plot(idx_gear:end,idx_mode) - 0.1 );
            assert( length(d_x_gear) == length(d_y_gear),...
                'Must have the same number of points in the axial and eigenvector')

            % Plot the perturbation model mode shapes (stiffness, MoI,
            % and external stiffness uncertainty, both sides). The
            % baseline uses the un-offset slice so the cosmetic -0.1
            % separation does not bias the sign or MAC calculations.
            d_y_gear_base = mat_eig_plot(idx_gear:end,idx_mode);

            [d_mac_min(idx_mode), idx_max_seq(idx_mode)] = plotPerturbedModeSet(...
                d_x_gear, d_y_gear_base, mat_eig_pert_sorted_stiff_pos_plot,...
                idx_gear:i_stat_nos, idx_mode, i_seq_steps,...
                i_mac_window_len, d_mode_line_thk, -0.1,...
                d_mac_min(idx_mode), idx_max_seq(idx_mode));

            [d_mac_min(idx_mode), idx_max_seq(idx_mode)] = plotPerturbedModeSet(...
                d_x_gear, d_y_gear_base, mat_eig_pert_sorted_stiff_neg_plot,...
                idx_gear:i_stat_nos, idx_mode, i_seq_steps,...
                i_mac_window_len, d_mode_line_thk, -0.1,...
                d_mac_min(idx_mode), idx_max_seq(idx_mode));

            [d_mac_min(idx_mode), idx_max_seq(idx_mode)] = plotPerturbedModeSet(...
                d_x_gear, d_y_gear_base, mat_eig_pert_sorted_MoI_pos_plot,...
                idx_gear:i_stat_nos, idx_mode, i_seq_steps,...
                i_mac_window_len, d_mode_line_thk, -0.1,...
                d_mac_min(idx_mode), idx_max_seq(idx_mode));

            [d_mac_min(idx_mode), idx_max_seq(idx_mode)] = plotPerturbedModeSet(...
                d_x_gear, d_y_gear_base, mat_eig_pert_sorted_MoI_neg_plot,...
                idx_gear:i_stat_nos, idx_mode, i_seq_steps,...
                i_mac_window_len, d_mode_line_thk, -0.1,...
                d_mac_min(idx_mode), idx_max_seq(idx_mode));

            [d_mac_min(idx_mode), idx_max_seq(idx_mode)] = plotPerturbedModeSet(...
                d_x_gear, d_y_gear_base, mat_eig_pert_sorted_ext_pos_plot,...
                idx_gear:i_stat_nos, idx_mode, i_seq_steps,...
                i_mac_window_len, d_mode_line_thk, -0.1,...
                d_mac_min(idx_mode), idx_max_seq(idx_mode));

            [d_mac_min(idx_mode), idx_max_seq(idx_mode)] = plotPerturbedModeSet(...
                d_x_gear, d_y_gear_base, mat_eig_pert_sorted_ext_neg_plot,...
                idx_gear:i_stat_nos, idx_mode, i_seq_steps,...
                i_mac_window_len, d_mode_line_thk, -0.1,...
                d_mac_min(idx_mode), idx_max_seq(idx_mode));

            % Locate the approximate zero crossings. Stored for the
            % deferred second-pass arrow drawing (see comment above).
            c_zero_x_gear{idx_mode} = calcZeroCrossings(d_x_gear, d_y_gear_base);

            clear d_y_gear_base

            % Plot dots to indicate stations
            plot(...
                d_x_gear,...
                d_y_gear,...
                '.k',...
                'MarkerSize', d_mode_marker_size...
                );

            % Create the lines for the mode shape
            plot(...
                d_x_gear,...
                d_y_gear,...
                'k',...
                'LineWidth', d_mode_line_thk...
                );

            % Include the twist symbols for the driven train? Stored for
            % the deferred second-pass drawing (see comment above).
            if ( b_plot_twist )

                % Skip ellipse for the degenerate mode
                if( ~( (idx_mode == 1) && ~b_supr_degen) )
                    c_twist_x_gear{idx_mode} = d_x_gear;
                    c_twist_y_gear{idx_mode} = d_y_gear;
                end
                clear d_x_gear d_y_gear 
            end

        end

        % Conjure up the twist symbols for the driver train. Stored for
        % the deferred second-pass drawing (see comment above) so the
        % axes InnerPosition reflects the final subplot layout.
        if ( b_plot_twist )      

            % Skip these for the degenerate mode
            if( ~( (idx_mode == 1) && ~b_supr_degen) )

                c_twist_axes{idx_mode} = h_axes;
                c_twist_x{idx_mode} = d_x;
                c_twist_y{idx_mode} = d_y;

            end
        end

        % Garbage collect
        clear d_x d_y

        % Setup the title
        str_title = [...
            'Mode no. ' num2str(idx_mode-(~b_supr_degen))...
            ];
        % If the inputs do not include uncertainties, MAC doesn't get
        % calculated, so skip over it in the plot header.
        if( idx_max_seq(idx_mode) >=0 )
            str_title = strcat(...
                str_title,...
                [...
                    ' | Min. MWMAC ' num2str(d_mac_min(idx_mode), '%0.2f')...
                    ' for station: ' num2str( idx_max_seq(idx_mode) )...
                ]...
                );
        end
        t = title(str_title);
        set(t, 'horizontalAlignment', 'left')
        set(t, 'units', 'normalized')
        h1 = get(t, 'position');
        set(t, 'position', [0 h1(2) h1(3)])

        % Create the mode frequency labels in hertz and CPM
        str_uncert_hz = '      ';
        if ( i_seq_steps > 0 )
            str_uncert_hz = [' ± ' num2str(d_omega_delR_plot(idx_mode)/(2*pi), '%5.3f') ' Hz      '];
        end
        str_uncert_cpm = '';
        if ( i_seq_steps > 0 )
            str_uncert_cpm = [' ± ' num2str(d_omega_delR_plot(idx_mode)*(30/pi), '%5.1f') ' CPM'];
        end
        str_mode_freq = [ num2str( d_omega_plot(idx_mode)/(2*pi), '%4.2f') ' Hz'...
            str_uncert_hz...
            num2str( d_omega_plot(idx_mode)*(30/pi), '%4.1f') ' CPM'...
            str_uncert_cpm];
        tx = text(1, h1(2)+0.05, str_mode_freq, 'Units','Normalized',...
            'FontWeight', 'bold');
        set(tx, 'horizontalAlignment', 'right')

        % Group title
        if idx_mode == 1
            tg = text(0.5, h1(2)+0.20, 'Normalized Mode Shapes (Eigenvectors)',...
                'Units','Normalized');
            set(tg, 'horizontalAlignment', 'center', 'FontSize',11,...
                'FontWeight','bold')
        end

    end

    % Draw the twist ellipses now that every subplot exists and the
    % figure layout (and each axes' InnerPosition) has stabilized.
    if ( b_plot_twist )
        for idx_mode = 1:i_num_modes

            if ( ~isempty(c_twist_x_gear{idx_mode}) )
                PlotTorsionalModeEllipses(...
                    c_twist_axes{idx_mode},...
                    c_twist_x_gear{idx_mode},...
                    c_twist_y_gear{idx_mode},...
                    i_n_ellipses)
            end

            if ( ~isempty(c_twist_x{idx_mode}) )
                PlotTorsionalModeEllipses(...
                    c_twist_axes{idx_mode},...
                    c_twist_x{idx_mode},...
                    c_twist_y{idx_mode},...
                    i_n_ellipses)
            end

        end
    end
    clear c_twist_axes c_twist_x c_twist_y c_twist_x_gear c_twist_y_gear

    % Draw the zero-crossing arrows now that every subplot exists and the
    % figure layout (and each axes' InnerPosition) has stabilized.
    for idx_mode = 1:i_num_modes

        if ( ~isempty(c_zero_x_driver{idx_mode}) )
            PlotZeroCrossingArrows(...
                c_zero_axes{idx_mode},...
                c_zero_x_driver{idx_mode},...
                0.0)
        end

        if ( ~isempty(c_zero_x_gear{idx_mode}) )
            PlotZeroCrossingArrows(...
                c_zero_axes{idx_mode},...
                c_zero_x_gear{idx_mode},...
                -0.1)
        end

    end
    clear c_zero_axes c_zero_x_driver c_zero_x_gear

    if length(str_plot_file) > 1
        set(h_mode_shapes, 'PaperOrientation', 'portrait');
        set(h_mode_shapes,'PaperUnits','normalized');
        set(h_mode_shapes,'PaperPosition', [0 0 0.8 0.5]);
        saveas(h_mode_shapes, [str_plot_file '_mode_shapes'], 'pdf')
        saveas(h_mode_shapes, [str_plot_file '_mode_shapes'], 'png')
    end

    clear d_x d_y
    clear d_mode_line_thk d_mode_marker_size
else
    h_mode_shapes = [];
    d_mac_min = [];
    idx_max_seq = [];
end

return

% ABOUT
% This function constructs the A matrix
function d_A = FormA(d_MoIp, d_kt, d_kt_ext, i_stat_nos, b_supr_out)

% Form the stiffness matrix
d_MoIp_diag = diag(d_MoIp);

d_stiffness = zeros(i_stat_nos, i_stat_nos);

for i_row_index=1:i_stat_nos

    for iColIndex=1:i_stat_nos

        if( iColIndex == 1 && i_row_index == 1 )
            d_stiffness(i_row_index, iColIndex) = d_kt(1) + d_kt_ext(1);
        else

            if( iColIndex == i_row_index )
                % Diagonal terms
                d_stiffness(i_row_index, iColIndex) = (d_kt( i_row_index - 1 ) +...
                    d_kt( i_row_index ) + d_kt_ext(i_row_index) );
            end

            if( ( i_row_index + 1 ) == iColIndex )

                % Off-diagonal terms
                d_stiffness(i_row_index, iColIndex) = -d_kt(i_row_index);
                d_stiffness(iColIndex, i_row_index) = -d_kt(i_row_index);
            end


        end

    end

end

% Display the stiffness matrix
if( ~b_supr_out)
    disp('Stiffness')
    disp(d_stiffness)
end

% Create the matrix
d_A=-d_MoIp_diag\d_stiffness;

return

% ABOUT
% Runs one perturbed eigen-solve (FormA + eig), sorts the resulting modes
% by frequency to match the nominal ordering, and returns the frequency
% delta relative to the nominal solution. Centralizes the
% FormA/eig/sort/display bookkeeping shared by every sequential
% perturbation case (stiffness, MoI, external stiffness; either side of
% the uncertainty) so it only needs to be written once.
%
% INPUT
% d_MoIp          (REQUIRED, NUMERIC VECTOR) Perturbed polar mass moment
%                 of inertia vector.
% d_kt            (REQUIRED, NUMERIC VECTOR) Perturbed torsional
%                 stiffness vector.
% d_kt_ext        (REQUIRED, NUMERIC VECTOR) Perturbed external
%                 stiffness vector.
% i_stat_nos      (REQUIRED, POSITIVE INTEGER) Number of stations.
% d_omega_sorted  (REQUIRED, NUMERIC VECTOR) Nominal (unperturbed) sorted
%                 natural frequencies, rad/s.
% b_supr_out      (REQUIRED, LOGICAL) Suppresses the intermediate display
%                 when true.
% str_label       (REQUIRED, CHAR) Label used in the debug display.
%
% OUTPUT
% mat_eig_pert_sorted (NUMERIC MATRIX) Perturbed eigenvectors, sorted to
%                 the same mode order as d_omega_sorted.
% d_delR          (NUMERIC VECTOR) Perturbed-minus-nominal frequency
%                 delta, rad/s.
function [mat_eig_pert_sorted, d_delR] = calcPerturbedMode(...
    d_MoIp, d_kt, d_kt_ext, i_stat_nos, d_omega_sorted, b_supr_out,...
    str_label)

% FormA's own matrix display is always suppressed for perturbation cases
% to keep the console output readable.
d_A_pert = FormA(d_MoIp, d_kt, d_kt_ext, i_stat_nos, true);
[mat_eig_pert, d_pert] = eig(d_A_pert);
d_omega_pert = sqrt( diag(-d_pert) );
[d_omega_pert, idx_sorted_pert] = sort(d_omega_pert);
mat_eig_pert_sorted = mat_eig_pert(:, idx_sorted_pert);

if( ~b_supr_out )
    disp(['d_omega_pert (' str_label ')'])
    disp(d_omega_pert * (30.0 / pi))
end

d_delR = (d_omega_pert - d_omega_sorted);

return

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% INPUT
%
% d_xc            (REQUIRED, DOUBLE) X coordinate of the ellipse center
%                  in axes data units.
%
% d_yc            (REQUIRED, DOUBLE) Y coordinate of the ellipse center
%                  in axes data units.
%
% d_a             (REQUIRED, POSITIVE DOUBLE) Vertical semi-axis of the
%                  ellipse in y-axis data units.
%
% d_b             (REQUIRED, POSITIVE DOUBLE) Horizontal semi-axis of the
%                  ellipse in x-axis data units.
%
% d_t             (REQUIRED, DOUBLE) Parametric angular location of the
%                  arrowhead on the ellipse in radians.
%
% d_direction     (REQUIRED, DOUBLE) Arrow direction. A positive value
%                  follows increasing ellipse parameter t; a negative
%                  value reverses the direction.
%
% d_px_per_x      (REQUIRED, POSITIVE DOUBLE) Number of display pixels per
%                  x-axis data unit.
%
% d_px_per_y      (REQUIRED, POSITIVE DOUBLE) Number of display pixels per
%                  y-axis data unit.
%
% d_head_length   (REQUIRED, POSITIVE DOUBLE) Arrowhead length in pixels.
%
% d_head_width    (REQUIRED, POSITIVE DOUBLE) Arrowhead width in pixels.
%
% OUTPUT
% None.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function AddEllipseArrowHead(...
    d_xc,...
    d_yc,...
    d_a,...
    d_b,...
    d_t,...
    d_direction,...
    d_px_per_x,...
    d_px_per_y,...
    d_head_length,...
    d_head_width)

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Calculate arrow tip position on ellipse.
    d_x_tip = d_xc + d_b * sin(d_t);
    d_y_tip = d_yc + d_a * cos(d_t);

    % Calculate tangent vector in data coordinates, scaling to account for
    % the number of pixels the ellipse will take up (otherwise you get
    % ginormous arrows on little ellipses when there are many subplots on a
    % figure). 
    d_scale_tan = ( d_head_length * d_px_per_x ) / 20000;
    d_dx = d_b * cos(d_t-d_scale_tan*sign(d_direction)) ;
    d_dy = -d_a * sin(d_t-d_scale_tan*sign(d_direction));
    clear d_scale_tan

    % Convert tangent to screen coordinates.
    d_dx_px = d_dx * d_px_per_x;
    d_dy_px = d_dy * d_px_per_y;

    % Apply desired direction.
    d_dx_px = d_direction * d_dx_px;
    d_dy_px = d_direction * d_dy_px;

    % Normalize tangent in screen coordinates.
    d_mag = hypot(d_dx_px, d_dy_px);

    d_u_x = d_dx_px / d_mag;
    d_u_y = d_dy_px / d_mag;

    % Unit vector perpendicular to tangent.
    d_n_x = -d_u_y;
    d_n_y =  d_u_x;

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Construct triangular arrowhead in screen-pixel coordinates.
    %
    %                       tip
    %                        *
    %                       / \
    %                      /   \
    %                     *-----*
    %

    d_base_x = -d_head_length * d_u_x;
    d_base_y = -d_head_length * d_u_y;

    d_half_width = d_head_width / 2;

    d_x1_px = ...
        d_base_x + d_half_width * d_n_x;

    d_y1_px = ...
        d_base_y + d_half_width * d_n_y;

    d_x2_px = ...
        d_base_x - d_half_width * d_n_x;

    d_y2_px = ...
        d_base_y - d_half_width * d_n_y;

    % Convert arrowhead offsets back to data coordinates.
    d_x_patch = [...
        d_x_tip,...
        d_x_tip + d_x1_px / d_px_per_x,...
        d_x_tip + d_x2_px / d_px_per_x...
        ];

    d_y_patch = [...
        d_y_tip,...
        d_y_tip + d_y1_px / d_px_per_y,...
        d_y_tip + d_y2_px / d_px_per_y...
        ];

    % Draw solid arrowhead.
    patch(...
        d_x_patch,...
        d_y_patch,...
        'k',...
        'EdgeColor', 'k'...
        );

return


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Copyright 2026 Robot Squirrel Productions.
%
% Confidential and proprietary computer code and data.
%
% All rights reserved. This computer code is proprietary to Robot Squirrel
% Productions and/or its affiliate(s) and may be covered by patents. It
% may not be used, disclosed, modified, transferred, or reproduced without
% prior written consent.
%
% ABOUT
% Plots elliptical shaft cross sections along a torsional mode shape to
% provide a visual indication of rotational displacement. The ellipse
% height is proportional to the absolute normalized mode amplitude, while
% the ellipse width is corrected for the displayed axes aspect ratio.
%
% Each ellipse includes a filled tangent arrowhead indicating the direction
% of rotation. Positive and negative mode amplitudes produce opposite
% arrow directions.
%
% When the model contains more than 20 stations, the function selects an
% approximately evenly spaced subset of stations to prevent the ellipses
% from obscuring the underlying mode shape.
%
% This function requires AddEllipseArrowHead().
%
% EXAMPLES
% PlotTorsionalModeEllipses(gca, d_x, d_y);
%
% PlotTorsionalModeEllipses(gca, d_x, d_y, 10);
%
% INPUT
% h_axes          (REQUIRED, AXES) Axes containing the torsional mode
%                 shape.
%
% d_x             (REQUIRED, NUMERIC VECTOR) X coordinates of the rotor
%                 stations. Values must be monotonically increasing.
%
% d_y             (REQUIRED, NUMERIC VECTOR) Normalized torsional mode
%                 amplitudes corresponding to d_x.
%
% i_n_ellipses    (OPTIONAL, POSITIVE INTEGER) Approximate number of
%                 ellipses displayed when more than 20 stations exist.
%                 Default is 13.
%
% OUTPUT
% None.
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function PlotTorsionalModeEllipses(...
    h_axes,...
    d_x,...
    d_y,...
    i_n_ellipses)

%% Parse the inputs

p = inputParser;

addRequired(...
    p,...
    'h_axes',...
    @(x) isgraphics(x, 'axes'));

addRequired(...
    p,...
    'd_x',...
    @(x) isnumeric(x) && isvector(x) && all(isfinite(x)));

addRequired(...
    p,...
    'd_y',...
    @(x) isnumeric(x) && isvector(x) && all(isfinite(x)));

addOptional(...
    p,...
    'i_n_ellipses',...
    13,...
    @(x) isnumeric(x) && isscalar(x) && ...
    isfinite(x) && x > 0 && fix(x) == x);

parse(...
    p,...
    h_axes,...
    d_x,...
    d_y,...
    i_n_ellipses);

%% Validate the input vectors

if length(d_x) ~= length(d_y)

    error(...
        'PlotTorsionalModeEllipses:VectorSizeMismatch',...
        'd_x and d_y must contain the same number of elements.');

end

if any(diff(d_x) <= 0)

    error(...
        'PlotTorsionalModeEllipses:NonmonotonicStations',...
        'd_x must contain monotonically increasing station locations.');

end

%% Initialize the ellipse geometry

d_deg_step = 5;

d_ellipse_pts = deg2rad(...
    0:d_deg_step:225);

d_ellipse_pts_end = deg2rad(...
    315:d_deg_step:360);

%% Calculate axes display scaling

% Force MATLAB to finish laying out the axes.
drawnow

% Save the original axes units.
str_units_old = h_axes.Units;

% Get the inner axes dimensions in pixels.
h_axes.Units = 'pixels';
d_pos = h_axes.InnerPosition;

% Restore the original axes units.
h_axes.Units = str_units_old;

% Calculate pixels per data unit.
d_px_per_x = ...
    d_pos(3) / diff(h_axes.XLim);

d_px_per_y = ...
    d_pos(4) / diff(h_axes.YLim);

% Select stations at which to plot ellipses

i_stat_nos = length(d_x);

i_idx_ellipse = 1:i_stat_nos;

% Reduce the number of ellipses for models with many stations.
if i_stat_nos > 20

    % Define evenly distributed target x coordinates.
    d_x_target = linspace(...
        min(d_x),...
        max(d_x),...
        i_n_ellipses);

    % Select the actual station nearest each target location.
    i_idx_ellipse = interp1(...
        d_x,...
        1:i_stat_nos,...
        d_x_target,...
        'nearest');

    i_idx_ellipse = ...
        round(unique(i_idx_ellipse));

    % Always include the first and last stations.
    i_idx_ellipse = unique([...
        1,...
        i_idx_ellipse,...
        i_stat_nos]);

end

% Plot the ellipses

% Preserve the original hold state.
b_hold = ishold(h_axes);

% Make h_axes current so the unqualified plot()/patch() calls below (and
% inside AddEllipseArrowHead) land on the intended panel rather than
% whichever axes last happened to be current.
axes(h_axes); 

hold(h_axes, 'on');

for idx_ell = i_idx_ellipse

    % Vertical semi-major axis in y-data units.
    d_a = abs(d_y(idx_ell));

    % Do not draw a degenerate ellipse at a torsional node.
    if ( abs(d_a) < 0.2 )
        continue
    end

    % Horizontal semi-minor axis corrected for display scaling.
    d_b = ...
        (d_a / sqrt(4)) * ...
        (d_px_per_y / d_px_per_x);

    % Plot the first portion of the ellipse.
    plot(...
        d_x(idx_ell) + ...
        d_b * sin(d_ellipse_pts),...
        d_a * cos(d_ellipse_pts),...
        '-k');

    % Plot the second portion of the ellipse.
    plot(...
        d_x(idx_ell) + ...
        d_b * sin(d_ellipse_pts_end),...
        d_a * cos(d_ellipse_pts_end),...
        '-k');

    % Determine the arrow direction

    d_direction = sign(d_y(idx_ell));

    if d_direction > 0

        d_t_arrow = deg2rad(225);

    else

        d_t_arrow = deg2rad(315);

    end

    % Add the arrowhead
    % The arrow heads need to scale based on the number of pixels or they
    % overwhelm the ellipse and look bad. Some tests show
    % 2 subplot d_px_per_y = 093
    % 3 subplot d_px_per_y = 057
    % 4 subplot d_px_per_y = 041
    % This shows I can divided d_px_per_y by 93 to a scale factor
    AddEllipseArrowHead(...
        d_x(idx_ell),...
        0.0,...
        d_a,...
        d_b,...
        d_t_arrow,...
        d_direction,...
        d_px_per_x,...
        d_px_per_y,...
        (d_px_per_y / 93 ) * 15.0 * d_a,...
        (d_px_per_y / 93 ) * 10.5 * d_a);

end

% Restore the axes

if ~b_hold
    hold(h_axes, 'off');
end

return

% ABOUT
% Plots one full set (all sequential-perturbation cases) of perturbed
% mode shape curves against a reference mode shape segment, color-coded
% by a piecewise MAC score, and tracks the running worst-case (minimum)
% MAC and the perturbation case that produced it. Shared by the driver
% and driven train segments, and by each perturbation type (stiffness,
% MoI; either side of the uncertainty).
%
% INPUT
% d_x                (REQUIRED, NUMERIC VECTOR) Axial station locations
%                    for this segment.
% d_y                (REQUIRED, NUMERIC VECTOR) Un-offset reference
%                    (nominal) mode shape segment.
% mat_eig_pert_plot  (REQUIRED, NUMERIC 3-D ARRAY) Normalized perturbed
%                    mode shapes, dimensions (perturbation case, station,
%                    mode).
% idx_range          (REQUIRED, NUMERIC VECTOR) Station indices (into the
%                    2nd dimension of mat_eig_pert_plot) for this segment.
% idx_mode           (REQUIRED, POSITIVE INTEGER) Mode column index.
% i_seq_steps        (REQUIRED, NONNEGATIVE INTEGER) Number of
%                    sequential perturbation cases.
% i_mac_window_len   (REQUIRED, POSITIVE INTEGER) Sliding MAC window
%                    width, in stations.
% d_mode_line_thk    (REQUIRED, POSITIVE DOUBLE) Nominal mode shape line
%                    thickness; perturbation lines are drawn thinner.
% d_y_offset         (REQUIRED, DOUBLE) Cosmetic vertical offset applied
%                    only to the plotted curve (e.g., -0.1 for the driven
%                    train), not to the sign/MAC calculations.
% d_mac_min_mode     (REQUIRED, DOUBLE) Running worst-case MAC for this
%                    mode, carried in from prior perturbation sets.
% idx_max_seq_mode   (REQUIRED, NUMERIC) Running perturbation case index
%                    that produced d_mac_min_mode.
%
% OUTPUT
% d_mac_min_mode     (DOUBLE) Updated running worst-case MAC.
% idx_max_seq_mode   (NUMERIC) Updated perturbation case index.
function [d_mac_min_mode, idx_max_seq_mode] = plotPerturbedModeSet(...
    d_x, d_y, mat_eig_pert_plot, idx_range, idx_mode, i_seq_steps,...
    i_mac_window_len, d_mode_line_thk, d_y_offset, d_mac_min_mode,...
    idx_max_seq_mode)

for idx_pert_mode = 1:i_seq_steps

    d_y_pert = mat_eig_pert_plot(idx_pert_mode, idx_range, idx_mode);
    d_sign = sign(dot(d_y, d_y_pert));

    % Calculate the modal assurance criterion (MAC) to color code the
    % perturbation mode shapes (gray is ok, red is a problem).
    d_mac = calcPiecewiseMAC(d_y, d_y_pert, i_mac_window_len);

    % Is this a new bad actor?
    if( d_mac < d_mac_min_mode )
        idx_max_seq_mode = idx_pert_mode;
        d_mac_min_mode = d_mac;
    end

    plot(...
        d_x,...
        ( d_y_pert * d_sign ) + d_y_offset,...
        'k',...
        'LineWidth', ( d_mode_line_thk * 0.33 ),...
        'Color', [ SetMACColor(d_mac) 0.5]...
        );

end

return

% ABOUT
% Locates the approximate zero crossings of a mode shape segment (the
% x-coordinate where the linearly-interpolated amplitude between two
% adjacent stations equals zero). Shared by the driver and driven train
% segments.
%
% INPUT
% d_x         (REQUIRED, NUMERIC VECTOR) Axial station locations.
% d_y         (REQUIRED, NUMERIC VECTOR) Un-offset mode shape amplitudes
%             corresponding to d_x.
%
% OUTPUT
% d_x_zeros   (NUMERIC VECTOR) X-coordinate of each zero crossing.
function d_x_zeros = calcZeroCrossings(d_x, d_y)

% A strict sign change (not a mere touch at zero) is required to flag a
% crossing; using "< 1" here would also match an exact-zero amplitude at
% either endpoint, double-marking that station and risking a degenerate
% (duplicate-point) division below if two adjacent stations are both
% exactly zero.
sign_modes = sign(d_y(1:end-1).*d_y(2:end));
idx_zeros = find(sign_modes < 0);

d_x_zeros = zeros(length(idx_zeros), 1);
for idx_xing = 1:length(idx_zeros)

    % Locate the x-coordinate for the zero crossing via direct linear
    % interpolation.
    d_x_zeros(idx_xing) = (...
        d_x(idx_zeros(idx_xing)) - d_y(idx_zeros(idx_xing)) *...
        (d_x(idx_zeros(idx_xing)+1) - d_x(idx_zeros(idx_xing))) /...
        (d_y(idx_zeros(idx_xing)+1) - d_y(idx_zeros(idx_xing))) ...
        );

end

return

% ABOUT
% Draws a downward-pointing arrowhead at each zero crossing location,
% with the tip landing exactly on the crossing. The arrowhead is sized
% in display pixels (rather than data units) so it looks consistent
% regardless of the number of stacked subplots; this requires the axes
% InnerPosition to already reflect its final layout, so callers must
% defer this until every subplot has been created (see
% PlotTorsionalModeEllipses for the same requirement).
%
% INPUT
% h_axes      (REQUIRED, AXES) Axes containing the mode shape segment.
% d_x_zeros   (REQUIRED, NUMERIC VECTOR) X-coordinate of each zero
%             crossing, as returned by calcZeroCrossings.
% d_y_offset  (REQUIRED, DOUBLE) Cosmetic vertical offset (e.g., -0.1 for
%             the driven train) so the arrow tip lands on the
%             correspondingly offset mode shape curve.
%
% OUTPUT
% None.
function PlotZeroCrossingArrows(h_axes, d_x_zeros, d_y_offset)

if isempty(d_x_zeros)
    return
end

% Force MATLAB to finish laying out the axes.
drawnow

% Make h_axes current so the unqualified plot()/patch() calls below land
% on the intended panel rather than whichever axes last happened to be
% current.
axes(h_axes);
b_hold = ishold(h_axes);
hold(h_axes, 'on');

% Save the original axes units.
str_units_old = h_axes.Units;
h_axes.Units = 'pixels';
d_pos = h_axes.InnerPosition;
h_axes.Units = str_units_old;

% Calculate pixels per data unit.
d_px_per_x = d_pos(3) / diff(h_axes.XLim);
d_px_per_y = d_pos(4) / diff(h_axes.YLim);

% Fixed pixel dimensions for the arrowhead, independent of subplot count.
d_head_len_px = 9;
d_head_half_width_px = 4;

for idx_x = 1:length(d_x_zeros)

    d_x_tip = d_x_zeros(idx_x);
    d_y_tip = d_y_offset;
    d_y_head_base = d_y_tip - (d_head_len_px / d_px_per_y);

    d_x_patch = [...
        d_x_tip,...
        d_x_tip + (d_head_half_width_px / d_px_per_x),...
        d_x_tip - (d_head_half_width_px / d_px_per_x)...
        ];

    d_y_patch = [...
        d_y_tip,...
        d_y_head_base,...
        d_y_head_base...
        ];

    patch(...
        d_x_patch,...
        d_y_patch,...
        'k',...
        'EdgeColor', 'k'...
        );

end

if ~b_hold
    hold(h_axes, 'off');
end

return

function vec_rgb = SetMACColor(d_mac)

% If the d_mac is empty, default to unity
if ( isempty( d_mac) )

    d_mac = 1.0;

end

% Guard against MAC values marginally outside [0, 1] from floating-point
% round-off.
d_mac = min( max( d_mac, 0.0 ), 1.0 );

% Linearly blend from medium grey (MAC = 1, good) to red (MAC = 0, bad).
vec_rgb_grey = [0.5, 0.5, 0.5];
vec_rgb_red = [1.0, 0.2, 0.2];

vec_rgb = vec_rgb_grey + ( vec_rgb_red - vec_rgb_grey ) * ( 1 - d_mac );

return