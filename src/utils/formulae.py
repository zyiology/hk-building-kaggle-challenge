def cooling_load_formula(
    flow_rate,
    inflow_temp,
    outflow_temp,
    specific_heat_capacity: float = 4.19,
):
    """
    Calculate the cooling load in watts.

    Parameters:
    flow_rate (float): The mass flow rate in kg/s.
    inflow_temp (float): The inlet temperature in degrees Celsius.
    outflow_temp (float): The outlet temperature in degrees Celsius.
    specific_heat_capacity (float): The specific heat capacity in J/(kg*K).

    Returns:
    float: The cooling load in watts.
    """
    return flow_rate * specific_heat_capacity * (inflow_temp - outflow_temp)
