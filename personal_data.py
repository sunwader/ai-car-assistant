"""Session-scoped vehicle profile without fictional compatibility matches."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from car_tools import DataSourceInvalidRequestError


PERSONAL_USER_ID = "personal_session"
PERSONAL_VEHICLE_ID = "personal_vehicle"


@dataclass(frozen=True)
class PersonalVehicle:
    manufacturer: str
    model: str
    year: int
    engine: str

    def __post_init__(self) -> None:
        for field_name in ("manufacturer", "model", "engine"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip() or len(value) > 80 or not value.isprintable():
                raise ValueError("Заполните марку, модель и двигатель (до 80 символов каждый).")
            object.__setattr__(self, field_name, value.strip())
        if (
            isinstance(self.year, bool)
            or not isinstance(self.year, int)
            or not 1886 <= self.year <= datetime.now().year + 1
        ):
            raise ValueError("Укажите корректный год выпуска автомобиля.")


class PersonalCarDataSource:
    """Expose a user-entered profile, but no unverified parts or prices."""

    def __init__(self, vehicle: PersonalVehicle) -> None:
        self.vehicle = vehicle

    def get_car_profile(self, user_id: str, vehicle_id: str) -> dict[str, Any]:
        if (user_id, vehicle_id) != (PERSONAL_USER_ID, PERSONAL_VEHICLE_ID):
            raise DataSourceInvalidRequestError("Selected personal vehicle does not match the session")
        return {
            "user_id": user_id,
            "vehicle_id": vehicle_id,
            "manufacturer": self.vehicle.manufacturer,
            "model": self.vehicle.model,
            "year": self.vehicle.year,
            "engine": self.vehicle.engine,
        }

    def search_parts_catalog(
        self, vehicle_id: str, part_category: str, brand: str | None
    ) -> dict[str, Any]:
        if vehicle_id != PERSONAL_VEHICLE_ID:
            raise DataSourceInvalidRequestError("Selected personal vehicle does not match the session")
        return {
            "vehicle_id": vehicle_id,
            "part_category": part_category,
            "parts": [],
            "note": "No verified catalog is connected for this personal vehicle. This does not mean compatible parts do not exist.",
        }

    def get_part_prices(self, part_numbers: list[str], currency: str) -> dict[str, Any]:
        raise DataSourceInvalidRequestError("No verified prices are connected for this personal vehicle")
