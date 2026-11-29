#!/bin/bash
# H / V fibre masks (prob254, level-0 CT grid) from the public AutomatedFiberVolumes polylines, for the ATLAS fibre side check (11-28)
U=/vesuvius/ufsm/atlas/bin/ufsm-atlas-11; F=/vesuvius/ufsm/fibers/raw; O=/vesuvius/ufsm/atlas/fib
UFSM_NCPU=6 ~/bin/memcap -m 16G ~/bin/lowprio $U fiber-raster $F/PHerc0175A_1mm_v2.afv $O/PHerc0175A --um 8.64 --ct /vesuvius/ufsm/v2/ct PHerc0175A/20250521115057-8.640um-1.2m-116keV-masked.zarr/0 > $O/r0175A.log 2>&1; echo "0175A rc $?"
UFSM_NCPU=6 ~/bin/memcap -m 16G ~/bin/lowprio $U fiber-raster $F/PHerc0125_3mm_v2.afv $O/PHerc0125 --um 9.362 --ct /vesuvius/ufsm/v2/ct PHerc0125/20250821151825-9.362um-1.2m-113keV-masked.zarr/0 > $O/r0125.log 2>&1; echo "0125 rc $?"
echo RASTER DONE
