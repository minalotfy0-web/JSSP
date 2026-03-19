"""Dataclasses for the input data."""

import json
import os
from typing import Any
from chili import decode

from dataclass_definition import (
    Equipment,
    GymInput,
    Order,
    Routing,
    EquipmentAvailability,
)


def read_data() -> GymInput:
    """
    Read data from the given directory.

    Converts the data from json in the given input directory and
    returns the Dataclass InferenceInput.
    """
    folder_location = "./input_json_files/"
    orders_json = read_json_file(folder_location, "orders.json")
    orders = [decode(d, Order) for d in orders_json]
    routing_json = read_json_file(folder_location, "routing.json")
    routing = {k: decode(routing_json[k], Routing) for k in routing_json}
    equipment_json = read_json_file(folder_location, "equipment.json")
    equipment = {k: decode(equipment_json[k], Equipment) for k in equipment_json}
    equipment_availability_json = read_json_file(
        folder_location, "equipment_availability.json"
    )
    equipment_availability = {
        k: decode(equipment_availability_json[k], list[EquipmentAvailability])
        for k in equipment_availability_json
    }

    return GymInput(
        orders=orders,
        routing=routing,
        equipment=equipment,
        equipment_availability=equipment_availability,
    )


def read_json_file(dir: str, file_name: str) -> Any:
    full_path = os.path.join(dir, file_name)
    with open(full_path) as f:
        return json.load(f)
