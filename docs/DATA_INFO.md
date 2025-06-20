Buildings A & B Date & Time Range: 1/1/2024 00:00 to 31/12/2024 23:45
Buildings C & D Date & Time Range: 1/5/2024 00:00 to 31/5/2024 23:45.
The raw data is located in `data/Buildings_Datasets`, with each building's data in `Building_X_summary_table.csv`, where X is the building identifier (A, B, C, or D). If you want to see the data, only read the first few rows, as the datasets are large.

* Building B has missing data! 19/04/2024 00:15 to 26/06/2024 00:00 and 21/12/2024 00:45 to 31/12/2024 23:45 are missing.

The data has already gone through some preprocessing, and is stored in `data/cooling_loading_calculated`. Please use that data.

Description of columns:
columns generally follow a `CHR-XX-{variable}` naming scheme.
CHR stands for chiller, while XX is the chiller ID. Here are the possible variables
AMP: Current
V: Voltage
KW: Power (kilowatts)
CHWSWT: Chilled Water Supply Water Temperature
CHWRWT: Chilled Water Return Water Temperature
CHWFWR: Chilled Water Flowrate

Some columns will have `L1-`, `L2-`, etc. before the variable, indicating the value for a given phase in the power supply.

Calculating cooling load (kW):
Power = Flowrate * C_p * deltaT,
where C_p=specific heat capacity, deltaT=temperature difference in Kelvin.
You may assume C_p=4.19kJ/kg/K.

The cooling load has already been calculated, and is stored in `CHR-XX-cooling_load`