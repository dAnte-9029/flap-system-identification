"""Resolve message definitions and allocation source at each recorded PX4 revision."""
from signals import HERE,pd
import subprocess
repo='/home/zn/PX4-Autopilot'
def git(*args):
    return subprocess.check_output(['git','-C',repo,*args],text=True).strip()
configs=pd.read_csv(HERE/'results/configs.csv.gz')
rows=[]
for rev,g in configs.groupby('firmware'):
    names=git('ls-tree','-r','--name-only',rev,'msg','src/lib/mixer_module','src/modules/control_allocator').splitlines()
    for file in ('ActuatorServos.msg','ActuatorMotors.msg','VehicleRatesSetpoint.msg','VehicleTorqueSetpoint.msg','RateCtrlStatus.msg','AirspeedValidated.msg','Airspeed.msg','DifferentialPressure.msg','Wind.msg','output_functions.yaml','ActuatorEffectivenessControlSurfaces.cpp'):
        path=next((n for n in names if n.endswith('/'+file)),None)
        content=git('show',rev+':'+path) if path else ''
        rows.append(dict(firmware=rev,flights=len(g),file=file,path=path,blob=git('rev-parse',rev+':'+path) if path else '',
                         source_contract=('SOURCE_SENSOR_1 = 1' in content or 'first airspeed sensor' in content.lower()) if file=='AirspeedValidated.msg' else None))
pd.DataFrame(rows).to_csv(HERE/'results/firmware.csv',index=False)
