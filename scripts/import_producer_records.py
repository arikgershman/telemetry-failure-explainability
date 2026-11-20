#!/usr/bin/env python3
"""Import original producer timing and terminal sidecars; never certify guesses."""
from telemetry_reasoning.sim.producer_records import main

if __name__ == "__main__":
    raise SystemExit(main())
