"""A personal profile must never inherit the Opel demo catalog or prices."""

import unittest

from car_tools import DataSourceInvalidRequestError
from personal_data import (
    PERSONAL_USER_ID, PERSONAL_VEHICLE_ID, PersonalCarDataSource, PersonalVehicle,
)


class PersonalDataTests(unittest.TestCase):
    def test_profile_is_returned_but_catalog_has_no_compatibility_claims(self) -> None:
        source = PersonalCarDataSource(PersonalVehicle("Ford", "Focus", 2012, "1.6"))
        profile = source.get_car_profile(PERSONAL_USER_ID, PERSONAL_VEHICLE_ID)
        self.assertEqual(profile["manufacturer"], "Ford")
        self.assertEqual(profile["engine"], "1.6")
        catalog = source.search_parts_catalog(PERSONAL_VEHICLE_ID, "front brake pads", None)
        self.assertEqual(catalog["parts"], [])
        self.assertIn("No verified catalog", catalog["note"])
        with self.assertRaises(DataSourceInvalidRequestError):
            source.get_part_prices(["13.0460-7117.2"], "RUB")

    def test_rejects_bad_profile_and_other_vehicle_id(self) -> None:
        with self.assertRaises(ValueError):
            PersonalVehicle("", "Focus", 2012, "1.6")
        with self.assertRaises(ValueError):
            PersonalVehicle("Ford", "Focus", 0, "1.6")
        source = PersonalCarDataSource(PersonalVehicle("Ford", "Focus", 2012, "1.6"))
        with self.assertRaises(DataSourceInvalidRequestError):
            source.get_car_profile(PERSONAL_USER_ID, "1")


if __name__ == "__main__":
    unittest.main()
