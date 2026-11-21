import pandas as pd
import pickle
from random import * 

## for supermarket schedule, items location
from topologicpy.Topology import Topology
from topologicpy.Vertex import Vertex

## courtroom
def courtroom_schedule(mu = 0.325, eta = 0, gdim = 3,epoch=None):
    agent_names = [f"P{i+1}" for i in range(10)]
    schedule_df = pd.DataFrame(agent_names,columns=['AgentName'])
    schedule_df['Infectious'] = False
    schedule_df.loc[schedule_df['AgentName'] == "P1", 'Infectious'] = True
    schedule_df['mu'] = 0.0
    schedule_df.loc[schedule_df['AgentName'] == "P1", 'mu'] = mu
    schedule_df['eta'] = eta
    schedule_df['Coordinates'] = [[5.7,0.6,1.8],[4.2,0.6,1.8],[2.7,0.6,1.8],[7.2,0.6,1.8],[6.9,3.7,1.8],
                                    [8.3,4.9,1.8],[8.3,4.3,1.8],[2.1,3.9,1.8],[3.7,5.3,1.8],[4.8,3.9,1.8]]

    activity_list = [
        ["talking", "talking", "talking", "talking", "talking", "talking", "talking", "talking"],  # p1a
        ["talking", "talking_loudly", "talking", "talking_loudly", "talking", "talking_loudly", "talking", "talking_loudly"],  # p2a
        ["talking", "resting", "talking", "resting", "talking", "resting", "talking", "resting"],  # p3a
        ["talking", "talking", "talking", "talking", "talking", "talking", "talking", "talking"],  # p4a
        ["talking_loudly", "talking_loudly", "talking_loudly", "talking_loudly"],  # p5a
        ["resting", "resting", "resting", "resting"],  # p6a
        ["resting", "resting", "resting", "resting"],  # p7a
        ["talking_loudly", "talking_loudly", "talking_loudly", "talking_loudly"],  # p8a
        ["resting", "resting", "resting", "resting"],  # p9a
        ["resting", "resting", "resting", "resting"],  # p10a
    ]

    times_list = [[[0*60,5*60],[5*60,23*60],[23*60,30*60],[30*60,55*60],[55*60,70*60],[70*60,104*60],[104*60,110*60],[110*60,180*60]]
    ,[[0*60,5*60],[5*60,23*60],[23*60,30*60],[30*60,55*60],[55*60,70*60],[70*60,104*60],[104*60,110*60],[110*60,180*60]]
    ,[[0*60,5*60],[5*60,23*60],[23*60,30*60],[30*60,55*60],[55*60,70*60],[70*60,104*60],[104*60,110*60],[110*60,180*60]]
    ,[[0*60,5*60],[5*60,23*60],[23*60,30*60],[30*60,55*60],[55*60,70*60],[70*60,104*60],[104*60,110*60],[110*60,180*60]]
    ,[[5*60,23*60],[30*60,55*60],[70*60,104*60],[110*60,180*60]]
    ,[[5*60,23*60],[30*60,55*60],[70*60,104*60],[110*60,180*60]]
    ,[[5*60,23*60],[30*60,55*60],[70*60,104*60],[110*60,180*60]]
    ,[[5*60,23*60],[30*60,55*60],[70*60,104*60],[110*60,180*60]]
    ,[[5*60,23*60],[30*60,55*60],[70*60,104*60],[110*60,180*60]]
    ,[[70*60,104*60]]]

    activity_list1 = [[f"P{i+1}",act] for i,ls in enumerate(activity_list) for act in ls]
    activity_df = pd.DataFrame(activity_list1,columns=['AgentName',"Activity"])

    times_list1 = [[f"P{i+1}",act[0],act[1]] for i,ls in enumerate(times_list) for act in ls]
    times_df = pd.DataFrame(times_list1,columns=['AgentName',"Start_Time","End_Time"])

    times_df = pd.merge(activity_df,times_df,on='AgentName')

    schedule_df = pd.merge(schedule_df,times_df,on='AgentName')
    schedule_df['Location'] = "cr"
    if epoch :
        pickle.dump(schedule_df, open(f"courtroom/schedule_df_{epoch}.pkl", "wb"))
    else:
        pickle.dump(schedule_df, open("courtroom/schedule_df.pkl", "wb"))

## carehome 
def carehome_schedule(mu = 0.065, eta = 0, gdim =3, epoch=None):
    schedules_ls = [["P1","br1_1",[-11,-2,1.8],0*3600,9*3600,"resting"],
                ["P1","cr1_1",[-11.9,-10.1,1.8],9*3600,12*3600,"talking"],
                ["P1","br1_2",[-10.2,-2.5,1.8],12*3600,14*3600,"resting"],
                ["P1","cr1_2",[-11.9,-11.9,1.8],14*3600,17*3600,"talking"],
                ["P1","cr2",[-7.7,-11,1.8],17*3600,20*3600,"talking"],
                ["P1","br1_3",[-11,-2,1.8],20*3600,24*3600,"resting"],       

                ["P2", "br1_1", [-8, -2, 1.8],      0*3600,  9*3600,"resting"],
                ["P2", "cr2_1", [-9.3, -8.5, 1.8],  9*3600, 12*3600,"talking"],
                ["P2", "br1_2", [-7.2, -2.5, 1.8], 12*3600, 14*3600,"resting"],
                ["P2", "cr1",   [-11.1, -11.1, 1.8], 14*3600, 17*3600,"talking"],
                ["P2", "cr2_2", [-9.3, -10.2, 1.8], 17*3600, 20*3600,"talking"],
                ["P2", "br1_3", [-8, -2, 1.8],     20*3600, 24*3600,"resting"],

                ["P3", "br1_1", [-5, -2, 1.8],        0*3600,  9*3600,"resting"],
                ["P3", "cr1",   [-12.9, -11.1, 1.8],  9*3600, 12*3600,"talking"],
                ["P3", "br1_2", [-5, -2, 1.8],       12*3600, 14*3600,"resting"],
                ["P3", "cr1_2", [-12.9, -11.1, 1.8], 14*3600, 17*3600,"talking"],
                ["P3", "cr2",   [-9.3, -8, 1.8],     17*3600, 20*3600,"talking"],
                ["P3", "br1_3", [-5, -2, 1.8],       20*3600, 24*3600,"resting"],

                ["P4", "br1_1", [-1, -2, 1.8],        0*3600,  9*3600,"resting"],
                ["P4", "cr2_1", [-9.3, -8, 1.8],      9*3600, 12*3600,"talking"],
                ["P4", "br1_2", [-1, -4.55, 1.8],    12*3600, 14*3600,"resting"],
                ["P4", "cr2_2", [-8.5, -8.2, 1.8],   14*3600, 17*3600,"talking"],
                ["P4", "cr1",   [-13.1, -11.1, 1.8], 17*3600, 20*3600,"talking"],
                ["P4", "br1_3", [-1, -2, 1.8],       20*3600, 24*3600,"resting"],

                ["P5", "br1_1", [-2,-6.7, 1.8],        0*3600,  9*3600,"resting"],
                ["P5", "cr1_1", [-11.1,-11.1, 1.8],    9*3600, 12*3600,"talking"],
                ["P5", "br1_2", [-1,-7.65, 1.8],      12*3600, 14*3600,"resting"],
                ["P5", "cr2",   [-9.2,-10.2, 1.8],    14*3600, 17*3600,"talking"],
                ["P5", "cr1_2", [-11.1, -11.1, 1.8],  17*3600, 20*3600,"talking"],
                ["P5", "br1_3", [-2, -6.7, 1.8],      20*3600, 24*3600,"resting"],

                ["P6", "br1_1", [-2,-10.7, 1.8],     0*3600,  9*3600,"resting"],
                ["P6", "cr2_1", [-9.3, -10.7, 1.8],   9*3600, 12*3600,"talking"],
                ["P6", "br1_2", [-1, -11.65, 1.8],   12*3600, 14*3600,"resting"],
                ["P6", "cr2_2", [-9.3, -8.2, 1.8],   14*3600, 17*3600,"talking"],
                ["P6", "cr1",   [-11.9, -10, 1.8],   17*3600, 20*3600,"talking"],
                ["P6", "br1_3", [-2, -10.7, 1.8],    20*3600, 24*3600,"resting"]]

    schedule_df = pd.DataFrame(schedules_ls, columns=["AgentName", "Location", "Coordinates", "Start_Time", "End_Time", "Activity"])
    schedule_df['Infectious'] = False
    schedule_df.loc[schedule_df['AgentName'] == "P1", 'Infectious'] = True
    schedule_df['mu'] = 0.0
    schedule_df.loc[schedule_df['AgentName'] == "P1", 'mu'] = mu
    schedule_df['eta'] = eta
    if epoch:
        pickle.dump(schedule_df, open(f"carehome/schedule_df_{epoch}.pkl", "wb"))
    else:
        pickle.dump(schedule_df, open("carehome/schedule_df.pkl", "wb"))

## supermarket
def supermarket_schedule(mu = 0.065, eta = 0, agent_num = 240, gdim = 3, epoch = None):
    item_vertices = Topology.Vertices(Topology.ByBREPPath(f'supermarket/{gdim}D/items.brep'))

    item_locations = []
    for v in item_vertices:
        item_locations.append([Vertex.X(v),Vertex.Y(v),1.8])


    location_name = ["door1","basket","sc1","sc2","sc3","counter","door2"]
    locations = [[1,-7,1.8],[1.1,-5.8,1.8],[-6.4,4,1.8],[-6.4,1.5,1.8],
                 [-6.4,-1,1.8],[-4.5,-5.5,1.8],[-1,-7,1.8]]

    # generate random schedules for each agent
    previous_counter_num = -1
    previous_checkout_time = -1

    schedule_ls = []
    for ii in range(agent_num):
        entering_time = 3600*8+ii*60
        schedule_ls.append([ii,location_name[0],locations[0],entering_time,entering_time+5,"walking"])
        schedule_ls.append([ii,location_name[1],locations[1],entering_time+15,entering_time+15,"walking"])
        start_time = entering_time+15
        for jj in range(6):
            time_interval = uniform(40, 80)
            schedule_ls.append([ii,str(jj),choice(item_locations),start_time,start_time+time_interval,"walking"])
            start_time = start_time+time_interval
        time_interval = uniform(40, 80)
        
        counter_num = choice(range(0,4,1))
        
        while counter_num == previous_counter_num and previous_checkout_time > start_time:
            counter_num = choice(range(0,4,1))
        
        schedule_ls.append([ii,location_name[counter_num+2],locations[counter_num+2],start_time,start_time+time_interval,"walking"])
        previous_counter_num = counter_num
        previous_checkout_time = start_time+time_interval
        schedule_ls.append([ii,'exit',locations[-1],start_time+time_interval,start_time+time_interval+10,"walking"])

        
    schedule_df = pd.DataFrame(schedule_ls, columns=["AgentName", "Location", "Coordinates", "Start_Time", "End_Time", "Activity"])
    schedule_df['eta'] = eta
    agent_feat_df = pd.DataFrame([[i,True,mu] if i%6 ==0 else [i,False,0]for i in range(agent_num)],
                columns= ['AgentName',"Infectious","mu"]
                )
    schedule_df = pd.merge(schedule_df,agent_feat_df,on=['AgentName'])

    if epoch:
        pickle.dump(schedule_df, open(f"supermarket/schedule_df_{epoch}.pkl", "wb"))
    else:
        pickle.dump(schedule_df, open("supermarket/schedule_df.pkl", "wb"))