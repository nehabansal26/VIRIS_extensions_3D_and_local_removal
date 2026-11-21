from random import * 
import os
from time import time
import pyvista as pv ## for 3D visualisation of virus concentration
import pickle ## for saving results
import adios4dolfinx
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime
from topology_generation import * ## module for creating 3D geometry of an indoor layout
from gmsh_creation import * ## module for generating a mesh
from agents_schedules import * ## module for creating agents' schedules
from agent_customization import * ## module for agent-base model, generating agents' trajectories
from virus_conc import * ## module for solving reaction-diffusion equation (airborne transmission model)
from infection_risk import * ## module to estimate probability of estimation

## diffusion coeff formula 
def diffusion_coeff(lambda_,leng,wd,ht):
    D = 0.8*lambda_*np.power(leng*wd*ht, 2/3)
    return D

## function to switch between global and local removal due to surface deposition
def removal_params(beta_, lambda_, gamma_, global_ = True):
    if global_ :
        return beta_ + lambda_ + gamma_
    else:
        return beta_ + lambda_
## fixed and primary parameters
### all the time params are in seconds and dimension params are in meters
parameters_dict = {
"courtroom" : {"L": 8.9,
               "W": 5.6,
                "H":3,
                # "dm": 300, 
                # "mu": 0.325,
                "eta": 0.0,
                "r_d":0,
                "lambda_ACH": 6.4e-5, ## air changes per sec
                "start_time": 0*3600, 
                "end_time": 3*3600,
                "time_step": 6},
}

beta_rate = 1.7e-4 ## virus deactivation rate per sec
gamma_rate = 1.1e-4 ## deposition removal rate per sec

## meshing param, same for all scenarioes
h = 0.2

## diffusion coefficient estimation
for indoor_set, param_dict in parameters_dict.items():
    if indoor_set in ["courtroom","supermarket"]: 
        parameters_dict[indoor_set]['D'] =  diffusion_coeff(param_dict['lambda_ACH'], param_dict['L'], param_dict['W'], param_dict['H'])
    elif indoor_set == "carehome":
        parameters_dict[indoor_set]['D'] =  diffusion_coeff(param_dict['lambda_ACH'],4,6,3) ## common room dimensions, where interaction takes place

for indoor_set in parameters_dict.keys():
    os.makedirs(f"{indoor_set}", exist_ok=True) ## create folder if doesn't exist
    for gdim in [2,3]:
        os.makedirs(f"{indoor_set}/{gdim}D", exist_ok=True) ## create folder if doesn't exist

scenario_function_dict = {"courtroom":[courtroom, courtroom_schedule, courtroom_mesh,courtroom_mesh],
                          "carehome":[carehome,carehome_schedule, carehome_supermarket_2Dmesh,carehome_supermarket_3Dmesh],
                          "supermarket":[supermarket, supermarket_schedule, carehome_supermarket_2Dmesh,carehome_supermarket_3Dmesh]
                          }


def run_sim(scenario, param_dict, gdim,
            mesh_file="indirect", run_topo_mesh = True ,
            run_agents = True, epoch = None):
    computation_time = [[scenario, gdim, time()]]

    print(f"Running for {gdim}D domain")

    if run_topo_mesh:
        ### 1. Create topologic geometry
        scenario_function_dict[scenario][0](param_dict["W"],
                                            param_dict["L"],
                                            param_dict["H"],
                                            exterior_wall_thickness=0.3, 
                                            gdim=gdim
                                            )
        computation_time.append([scenario, gdim, time()])

        ### 2. Create mesh
        if gdim == 2:
            domain , facet_tags = scenario_function_dict[scenario][2](param_dict["L"],
                                                param_dict["W"],
                                                param_dict["H"],
                                                scenario = scenario,
                                                mesh_size=h,gdim=gdim)
        elif gdim == 3:
            domain , facet_tags = scenario_function_dict[scenario][3](param_dict["L"],
                                                param_dict["W"],
                                                param_dict["H"],
                                                scenario = scenario,
                                                mesh_size=h,gdim=gdim)
        computation_time.append([scenario, gdim, time()])
    
    if run_agents :
        ### 3. Create agents schedules
        scenario_function_dict[scenario][1](mu = param_dict['mu'],
                                                eta = param_dict['eta'],
                                                gdim = gdim,
                                                epoch = epoch
                                                )
        computation_time.append([scenario, gdim, time()])
            
        ### 4. Create agents
        agent_creation(gdim=gdim,
                        param_dict=param_dict,
                        scenario=scenario,  
                        epoch = epoch  
                        )
        computation_time.append([scenario, gdim, time()])
    
    ### 5. Compute virus concentration
    get_virus_conc(scenario=scenario,
                    gdim=gdim,
                    sigma=0.2,
                    param_dict=param_dict,
                    # domain=domain,
                    # facet_tags=facet_tags,
                    mesh_file=mesh_file,
                    epoch = epoch
                    )
    computation_time.append([scenario, gdim, time()])

    ### 6. Compute infection risk
    get_agent_inf_risk(scenario=scenario,
                    gdim=gdim,
                    param_dict=param_dict,
                    # domain = domain,
                    # facet_tags= facet_tags,
                    mesh_file = mesh_file,
                    epoch = epoch
                    )
    computation_time.append([scenario, gdim, time()])
    
    print(f"Simulation complete in {gdim}D domain for a {scenario}!")
    ct = datetime.datetime.now()
    time_stamp_ext = ct.strftime("%d_%M_%Y_%H_%M")
    pickle.dump(computation_time, open(f"{scenario}/{gdim}D/computation_time_{mesh_file}_{param_dict['global_dep_removal']}_{time_stamp_ext}.pkl","wb"))

## VIRIS simulations ##
global_dep_removal = True

for indoor_set, param_dict in parameters_dict.items():
    parameters_dict[indoor_set]['k'] = removal_params(beta_rate, param_dict['lambda_ACH'], gamma_rate, global_ = global_dep_removal)
    parameters_dict[indoor_set]['global_dep_removal'] = global_dep_removal
    parameters_dict[indoor_set]['name_ext'] = f"{global_dep_removal}_indirect"
    parameters_dict[indoor_set]['r_d'] = 0

mesh_file = 'indirect'
run_topo_mesh = False
run_agents = False
gdim = 2
scenario = 'courtroom'
base_params = parameters_dict[scenario]
with ProcessPoolExecutor(max_workers=10) as pool:
    jobs = {}
    for mu in np.arange(0,1.1,0.1):
        for dm in np.arange(50,325,25):
            name_ext = (
                f"_{mesh_file}"
                f"_{base_params['global_dep_removal']}"
                f"_mu{mu}_dm{dm}"
            )
            params = dict(base_params,name_ext=name_ext, mu = mu, dm= dm)
            future = pool.submit(run_sim, scenario, params, gdim, mesh_file,
                                  run_topo_mesh, run_agents)
            jobs[future] = name_ext

    for done, future in enumerate(as_completed(jobs), start=1):
        name_ext = jobs[future]
        try:
            future.result()
        except Exception as exc:
            raise RuntimeError(f"Simulation failed: {name_ext}") from exc

        print(f"[{done}/{len(jobs)}] Finished {name_ext}", flush=True)


## VIRIS-3D-L simulations ##
global_dep_removal = False

for indoor_set, param_dict in parameters_dict.items():
    parameters_dict[indoor_set]['k'] = removal_params(beta_rate, param_dict['lambda_ACH'], gamma_rate, global_ = global_dep_removal)
    parameters_dict[indoor_set]['global_dep_removal'] = global_dep_removal
    parameters_dict[indoor_set]['r_d'] = gamma_rate
    parameters_dict[indoor_set]['name_ext'] = f"{global_dep_removal}_indirect"

mesh_file = 'indirect'
run_topo_mesh = False
run_agents = False
gdim = 3
scenario = 'courtroom'
base_params = parameters_dict[scenario]
with ProcessPoolExecutor(max_workers=10) as pool:
    jobs = {}
    for mu in np.arange(0,1.1,0.1):
        for dm in np.arange(50,325,25):
            name_ext = (
                f"_{mesh_file}"
                f"_{base_params['global_dep_removal']}"
                f"_mu{mu}_dm{dm}"
            )
            params = dict(base_params,name_ext=name_ext, mu = mu, dm= dm)
            future = pool.submit(run_sim, scenario, params, gdim, mesh_file,
                                  run_topo_mesh, run_agents)
            jobs[future] = name_ext

    for done, future in enumerate(as_completed(jobs), start=1):
        name_ext = jobs[future]
        try:
            future.result()
        except Exception as exc:
            raise RuntimeError(f"Simulation failed: {name_ext}") from exc

        print(f"[{done}/{len(jobs)}] Finished {name_ext}", flush=True)
