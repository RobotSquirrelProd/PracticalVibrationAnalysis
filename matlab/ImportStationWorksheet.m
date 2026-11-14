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
% This function imports the station definitions for the adjustable speed
% machine.
%
% EXAMPLE
% str_workbook_file = 'Adj_Speed_Station_Properties.xlsx';
% [struct_stations, tbl_station_props] =...
%   ImportStationWorksheet(str_workbook_file);
%
% INPUT
% str_workbook_file ( REQUIRED, VALID FILE) - string with path and filename for
%   the Excel spreadsheet with the station properties.
% str_sheet_name ( PARAMETER, STRING ) - string with the sheet name. If not
%   provided this defaults to 1 (the first sheet).
% str_data_range ( PARAMETER, VALID EXCEL DATA RANGE ) - String/char with
%   the data range for import. Defaults to "A4:AC38"
%
% OUTPUT
% struct_stations (MATLAB STRUCTURE) - This structure contains the geometry
% and properties needed for free-free and forced torsional vibration. The
% structure has these fields:
%   StationAxial (DOUBLE) - Station axial location in the plots. This is
%       not used in stiffess or polar mass calculations.
%   ID (DOUBLE) - Section inside diameter
%   ID_Tol_Min (DOUBLE) - Lower tolerance for section inside diameter
%   ID_Tol_Max (DOUBLE) - Upper tolerance for section inside diameter
%   OD (DOUBLE) - Section outside dimeter
%   OD_Tol_Min (DOUBLE) - Lower tolerance for section outside diameter
%   OD_Tol_Max (DOUBLE) - Upper tolerance for section outside diameter
%   Length (DOUBLE) - Section length
%   Length_Tol_Min (DOUBLE) - Lower tolerance for the section length
%   Length_Tol_Max (DOUBLE) - Upper tolerance for the section length
%   MoI (DOUBLE) - Station moment of inertia (MoI)
%   SpWtLbfin3 (DOUBLE) - Specific weight 
%   SpWtLbfin3_Tol_Min (DOUBLE) - Lower tolerance for the specific weight 
%   SpWtLbfin3_Tol_Max (DOUBLE) - Upper tolerance for the specific weight 
%
% tbl_station_props (MATLAB TABLE) - Raw table with all the data from the
%   worksheet.
%
% B. Howard
% 7 Sep 2024
%
% Revision - 26 Apr 2026
% Added input parser
%
function [struct_stations, tbl_station_props] =...
    ImportStationWorksheet(str_workbook_file, varargin)

% Instantiate the parser
p = inputParser;
p.FunctionName = mfilename;

% Establish validation rules
validWorkbookFile = @(x) validateattributes(x, ...
    {'char', 'string'}, {'scalartext'}, mfilename, ...
    'str_workbook_file', 1);

validSheetName = @(x) validateattributes(x, ...
    {'char', 'string', 'numeric'}, {}, mfilename, ...
    'str_sheet_name', 2);

function validDataRange(x)

    validateattributes(x, {'char', 'string'}, {'scalartext'}, ...
        mfilename, 'str_data_range');

    is_valid = ~isempty(regexp(char(x), ...
        '^[A-Z]+[1-9]\d*:[A-Z]+[1-9]\d*$', 'once'));

    assert(is_valid, ...
        'RSP:ImportStationWorksheet:InvalidDataRange', ...
        'str_data_range must be a valid Excel range, such as "A4:AC38".');

end

addRequired(p, 'str_workbook_file', validWorkbookFile);
% If no sheet is specified, read first sheet
addParameter(p, 'str_sheet_name', 1, validSheetName);
addParameter(p, 'str_data_range', "A4:AC38", @validDataRange);

% Perform the parse
parse(p, str_workbook_file, varargin{:});

% Bring the resulst into the functin
str_workbook_file = string(p.Results.str_workbook_file);
str_sheet_name = p.Results.str_sheet_name;
str_data_range = p.Results.str_data_range;

if ~isfile(str_workbook_file)
    error('RSP:ImportStationWorksheet:InvalidWorkbookFile', ...
        'The workbook file does not exist: %s', str_workbook_file);
end

if isnumeric(str_sheet_name)
    validateattributes(str_sheet_name, {'numeric'}, ...
        {'scalar', 'integer', 'positive'}, mfilename, ...
        'str_sheet_name', 2);
else
    str_sheet_name = string(str_sheet_name);
    validateattributes(str_sheet_name, {'string'}, ...
        {'scalartext', 'nonempty'}, mfilename, ...
        'str_sheet_name', 2);
end

%% Set up the Import Options and import the data
opts = spreadsheetImportOptions("NumVariables", 29);

% Specify sheet and range
opts.Sheet = str_sheet_name;
opts.DataRange = str_data_range;

% Specify column names and types
opts.VariableNames = ["Var1",...
    "StationNo", "StationName", "StationAxial"...
    "ID", "ID_Tol_Min", "ID_Tol_Max",...
    "OD", "OD_Tol_Min", "OD_Tol_Max",...
    "Length", "Length_Tol_Min", "Length_Tol_Max",...
    "AdditionalElement", "Mass", "Additional_MoI",...
    "SpWtLbfin3", "SpWtLbfin3_Tol_Min","SpWtLbfin3_Tol_Max",...
    "ModElasticityLbfin2", "Poisson",...
    "ShearMod", "IpIn4", "IpIn4_Unc",...
    "WR2lbfInS2", "Stiffness",...
    "C_Int", "C_Ext", "Source"];
opts.SelectedVariableNames = opts.VariableNames(2:end);
opts.VariableTypes = ["char",...
    "double", "string", "double",...
    "double", "double", "double",...
    "double", "double", "double",...
    "double", "double", "double",...
    "string", "double", "double",...
    "double", "double", "double",...
    "double", "double",...
    "double", "double", "double", ...
    "double", "double",...
    "double", "double", "string"];

% Specify variable properties
opts = setvaropts(opts, [...
    "Var1", "StationName", "AdditionalElement", "Source"...
    ],...
    "WhitespaceRule", "preserve");
opts = setvaropts(opts, [...
    "Var1", "StationName", "AdditionalElement", "Source"...
    ],...
    "EmptyFieldRule", "auto");

% Import the data
tbl_station_props = readtable(str_workbook_file, opts, "UseExcel", false);

% Map table fields to structure fields.
struct_stations=struct();
struct_stations.StationAxial = tbl_station_props.StationAxial;
struct_stations.ID = tbl_station_props.ID;
struct_stations.ID_Tol_Min = tbl_station_props.ID_Tol_Min;
struct_stations.ID_Tol_Max = tbl_station_props.ID_Tol_Max;
struct_stations.OD = tbl_station_props.OD;
struct_stations.OD_Tol_Min = tbl_station_props.OD_Tol_Min;
struct_stations.OD_Tol_Max = tbl_station_props.OD_Tol_Max;
struct_stations.Length = tbl_station_props.Length;
struct_stations.Length_Tol_Min = tbl_station_props.Length_Tol_Min;
struct_stations.Length_Tol_Max = tbl_station_props.Length_Tol_Max;
struct_stations.Additional_MoI = tbl_station_props.Additional_MoI;
struct_stations.SpWtLbfin3 = tbl_station_props.SpWtLbfin3;
struct_stations.SpWtLbfin3_Tol_Min = tbl_station_props.SpWtLbfin3_Tol_Min;
struct_stations.SpWtLbfin3_Tol_Max = tbl_station_props.SpWtLbfin3_Tol_Max;
struct_stations.ModElasticityLbfin2 =...
    tbl_station_props.ModElasticityLbfin2;
struct_stations.Poisson = tbl_station_props.Poisson;
struct_stations.ShearMod = tbl_station_props.ShearMod;
struct_stations.IpIn4 = tbl_station_props.IpIn4;
struct_stations.IpIn4_Unc = tbl_station_props.IpIn4_Unc;
struct_stations.WR2lbfInS2 = tbl_station_props.WR2lbfInS2;
struct_stations.Stiffness = tbl_station_props.Stiffness;

end