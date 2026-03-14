"""All dataclass for the input and output data."""

from dataclasses import dataclass


####################################################################
# input dataclasses


@dataclass
class Equipment:
    """Unique id of the machine."""

    id: int
    external: bool
    oven: bool
    busy: bool

@dataclass
class EquipmentAvailability:
    """Availability of the equipment."""

    id: int
    start_second: int
    end_second: int
    status: str  # either "AVAILABLE" or "UNAVAILABLE"


@dataclass
class Operation:
    """Id of the step. Only unique within a single Routing."""

    id: int
    equipment_id: int
    process_time: int
    completed: bool
    start_time: int
    end_time: int


@dataclass
class Routing:
    """Unique id of the routing and operations data."""

    id: int
    operations: list[Operation]


@dataclass
class Order:
    """Order data class."""

    id: int
    routing_id: int
    priority: int
    completed: bool
    start_time: int
    end_time: int



@dataclass
class GymInput:
    """The input data for gym."""

    orders: list[Order]
    routing: dict[str, Routing]
    equipment: dict[str, Equipment]
    equipment_availability: dict[str, list[EquipmentAvailability]]


####################################################################
# Output dataclasses


@dataclass
class OperationEntry:
    """An entry in the GymOutput."""

    equipment_id: str
    order_id: str
    operation_id: str
    start_offset_secs: int
    end_offset_secs: int


@dataclass
class GymOutput:
    """The final GymOutput."""

    shift_matrix: list[OperationEntry]
