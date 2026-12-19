"""Exceptions for integration errors"""

from atom.data.data_group import ParcelState

#### Error handling
class SegmentIntegrationError(RuntimeError):
    def __init__(self, message: str, parcel_state_start: ParcelState):
        super().__init__(message)
        self.parcel_state_start = parcel_state_start # The starting parcel leading to this failure
