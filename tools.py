
import math

from datetime import datetime
from langchain_core.tools import tool
from ddgs import DDGS


# 1. Calculator tool

@tool
def calculator(
    a: float,
    b: float,
    operation: str
) -> str:
    """Perform arithmetic operations.

    Supported operations: add, subtract,
    multiply, divide, power and modulo.
    """

    try:

        operation = operation.lower().strip()

        if operation == "add":
            result = a + b

        elif operation == "subtract":
            result = a - b

        elif operation == "multiply":
            result = a * b

        elif operation == "divide":

            if b == 0:
                return "Error: Division by zero."

            result = a / b

        elif operation == "power":
            result = a ** b

        elif operation == "modulo":

            if b == 0:
                return "Error: Modulo by zero."

            result = a % b

        else:
            return "Error: Unsupported operation."

        if not isinstance(result, (int, float)):
            return "Error: Unsupported result type."

        if not math.isfinite(result):
            return "Error: Result is not finite."

        return str(result)

    except Exception as error:

        return f"Calculation error: {error}"


# 2. Web search tool

@tool
def web_search(query: str) -> str:
    """Search the web for current information,
    recent events and external knowledge.
    Returns search summaries and source URLs.
    """

    try:

        results = DDGS().text(
            query,
            max_results=5
        )

        if not results:
            return "No search results found."

        formatted_results = []

        for index, result in enumerate(results, 1):

            formatted_results.append(
                f"Result {index}\n"
                f"Title: {result.get('title', '')}\n"
                f"Description: {result.get('body', '')}\n"
                f"Source: {result.get('href', '')}"
            )

        return "\n\n".join(formatted_results)

    except Exception as error:

        return f"Web search failed: {error}"


# 3. Date and time tool

@tool
def get_current_datetime() -> str:
    """Return the current local date,
    time, day and timezone of the server.
    """

    now = datetime.now().astimezone()

    return now.strftime(
        "%A, %d %B %Y, %I:%M:%S %p %Z (%z)"
    )


# 4. Unit conversion tool

@tool
def unit_converter(
    value: float,
    from_unit: str,
    to_unit: str
) -> str:
    """Convert supported units of length,
    mass and temperature.

    Length: km, m, cm, mm, mile
    Mass: kg, g, lb
    Temperature: celsius, fahrenheit
    """

    from_unit = from_unit.lower().strip()
    to_unit = to_unit.lower().strip()

    length_units = {
        "km": 1000,
        "m": 1,
        "cm": 0.01,
        "mm": 0.001,
        "mile": 1609.344
    }

    mass_units = {
        "kg": 1,
        "g": 0.001,
        "lb": 0.45359237
    }

    if (
        from_unit in length_units
        and to_unit in length_units
    ):

        result = (
            value * length_units[from_unit]
            / length_units[to_unit]
        )

    elif (
        from_unit in mass_units
        and to_unit in mass_units
    ):

        result = (
            value * mass_units[from_unit]
            / mass_units[to_unit]
        )

    elif (
        from_unit == "celsius"
        and to_unit == "fahrenheit"
    ):

        result = value * 9 / 5 + 32

    elif (
        from_unit == "fahrenheit"
        and to_unit == "celsius"
    ):

        result = (value - 32) * 5 / 9

    elif (
        from_unit == to_unit
        and from_unit in (
            set(length_units)
            | set(mass_units)
            | {"celsius", "fahrenheit"}
        )
    ):

        result = value

    else:

        return "Error: Unsupported unit conversion."

    return f"{value} {from_unit} = {result} {to_unit}"


# 5. Register all tools

tools = [
    calculator,
    web_search,
    get_current_datetime,
    unit_converter
]
