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
% Calculates the Modal Assurance Criterion (MAC) between a set of
% reference mode shapes and a set of test mode shapes. The MAC quantifies
% the correlation between a reference and a test mode shape, ranging from
% 0 (no correlation) to 1 (identical up to a complex scale factor).
%
% Mode shapes are stored as matrix columns (rows are degrees of freedom,
% columns are modes), consistent with the convention used by eig(). A
% single mode shape supplied as a plain row or column vector is treated
% as one mode regardless of its orientation.
%
% EXAMPLE
% mat_MAC = calcMAC(mat_eig_ref, mat_eig_test);
%
% INPUT
% mat_eig_ref  (REQUIRED, NUMERIC MATRIX) Reference mode shapes. Rows are
%   degrees of freedom, columns are modes. A vector is treated as a
%   single mode shape regardless of orientation.
%
% mat_eig_test (REQUIRED, NUMERIC MATRIX) Test mode shapes to compare
%   against the reference set. Must describe the same number of degrees
%   of freedom (rows) as mat_eig_ref. A vector is treated as a single
%   mode shape regardless of orientation.
%
% OUTPUT
% mat_MAC      (DOUBLE MATRIX) MAC values, where mat_MAC(i, j) is the MAC
%   between reference mode i and test mode j. Values range from 0 to 1.
%
% Brian Howard
% 16 Aug 2026
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function mat_MAC = calcMAC(mat_eig_ref, mat_eig_test)

% Validate the inputs.
validateattributes(mat_eig_ref, {'numeric'}, ...
    {'2d', 'nonempty', 'finite'}, 'calcMAC', 'mat_eig_ref');

validateattributes(mat_eig_test, {'numeric'}, ...
    {'2d', 'nonempty', 'finite'}, 'calcMAC', 'mat_eig_test');

% A plain vector is a single mode shape, so orient it as a column
% regardless of how it was supplied.
if isvector(mat_eig_ref)
    mat_eig_ref = mat_eig_ref(:);
end

if isvector(mat_eig_test)
    mat_eig_test = mat_eig_test(:);
end

% Both mode shape sets must describe the same number of degrees of
% freedom to be compared.
if size(mat_eig_ref, 1) ~= size(mat_eig_test, 1)
    error('calcMAC:DegreeOfFreedomMismatch', ...
        ['mat_eig_ref and mat_eig_test must have the same number of ' ...
        'rows (degrees of freedom). Got %d and %d.'], ...
        size(mat_eig_ref, 1), size(mat_eig_test, 1));
end

% A zero mode shape has no defined direction, so its MAC is undefined.
d_norm_ref = sum(abs(mat_eig_ref).^2, 1)';
d_norm_test = sum(abs(mat_eig_test).^2, 1);

if any(d_norm_ref == 0) || any(d_norm_test == 0)
    error('calcMAC:ZeroNormModeShape', ...
        'mat_eig_ref and mat_eig_test must not contain an all-zero mode shape.');
end

% Compute every reference/test mode pair with a single matrix multiply
% instead of looping over mode pairs.
d_num = abs(mat_eig_ref' * mat_eig_test).^2;

mat_MAC = real(d_num ./ (d_norm_ref * d_norm_test));

end