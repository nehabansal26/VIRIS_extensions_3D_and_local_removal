from topologicpy.Wire import Wire
from topologicpy.Vertex import Vertex
from topologicpy.Helper import Helper
from topologicpy.Graph import Graph
from topologicpy.Cluster import Cluster
from topologicpy.Topology import Topology
from topologicpy.Dictionary import Dictionary
from topologicpy.Face import Face
from topologicpy.Shell import Shell
import numpy as np
nan = np.nan
import pickle

# Define the class for agent, event and schedule
class individual:
    def __init__(self, name="Untitled", infectious=False, mu=0.065, dm=100, rep=None, speed=1.5, 
                 eta=0, schedule=None, event_list=None, trajectory=None, height = 1.8, edgeKey = "length"):
        self.name = name
        self.infectious = infectious
        self.rep = rep
        self.speed = speed
        self.schedule = schedule
        self.event_list = event_list if event_list is not None else []      # corresponding to time_steps
        self.trajectory = trajectory if trajectory is not None else []      # corresponding to time_steps
        self.location = None                # current location
        self.path = None                    # current path
        self.event = None                   # current event
        self.mu = mu
        self.dm = dm
        self.I = np.log(0.5)/(-dm)
        self.eta = eta                      # mask efficiency, 0 for not wearing a mask
        self.virus_load = np.array([0])
        self.risk = np.array([0])
        self.height = height                # height of the individual
        self.edgeKey = edgeKey
        
    def get_current_event(self, current_time):
        current_event = None
        # Compute target_location based on current_time. Where should this agent be?
        events = self.schedule.events #The events are sorted by start time and duration.
        for event in events:
            start_time = event.start_time
            end_time = event.end_time
            if start_time <= current_time < end_time:
                current_event = event
                break
        if current_event:
            return current_event
        else:
            return None
    
    def get_current_position(self, current_time, previous_time, graph):
        # Based on current time, the agent can be at one of two events or travelling between them.
        self.event = self.get_current_event(current_time)
        # Set the default status of the agent as stationary
        self.moving = False
        if self.event:
            previous_event = self.get_current_event(previous_time)
            if self.schedule.events.index(self.event) == len(self.schedule.events) - 1:
                return Graph.NearestVertex(graph, Vertex.ByCoordinates(self.event.location))
            target_event = self.schedule.events[self.schedule.events.index(self.event)+1]
            # path: get positions, find nearest vertex, compute shortest distance
            current_location = self.event.location
            c_vertex = Graph.NearestVertex(graph, Vertex.ByCoordinates(current_location))
            if self.path == None or self.event!=previous_event:
                target_location = target_event.location
                t_vertex = Graph.NearestVertex(graph, Vertex.ByCoordinates(target_location))
                self.path = Graph.ShortestPath(graph, c_vertex, t_vertex, edgeKey=self.edgeKey)
            if not self.path == None:
                distance = Wire.Length(self.path)
                if distance == None:
                    distance = 0
                # agent needs to be at target_event at its start time.
                duration = distance/self.speed
                # find out the time to leave (tl) = target_event.start_time - duration.
                time_to_leave = target_event.start_time - duration
                # If tl is larger than or equal to current_time then return the current_event's position.
                if time_to_leave >= current_time:
                    return c_vertex # It is not time to leave yet.
                else:
                    # Find the fraction by dividing (current_time - tl)/duration. Call that u.
                    # Find a vertex on the shortest path by using Wire.VertexByParameter(path, u)
                    self.moving = True
                    u = (current_time - time_to_leave)/duration
                    return Wire.VertexByParameter(self.path, u)
            return c_vertex
        else:
            return None

class schedule:
    def __init__(self, name="Untitled", events=[]):
        self.name = name
        start_times = [e.start_time for e in events]
        durations = [e.duration() for e in events]
        self.events = Helper.Sort(events, start_times, durations)

class event:
    def __init__(self, name, location, start_time, end_time, activity):
        self.name = name
        self.location = location  
        self.start_time = start_time
        self.end_time = end_time
        self.activity = activity
    def duration(self):
        return (self.end_time - self.start_time)

class activity:
    def __init__(self,name,p,Rt):
        self.name = name
        self.p = p
        self.Rt = Rt

# activities
activity_dict = {"resting" : activity('resting',1.8e-4,8),
                "talking" : activity('talking',2.2e-4,40),
                "talking_loudly" : activity('talking loudly',2.5e-4,80),
                "walking" : activity('walking',1.1e-3,145)}


def graph_with_edge_distance(face,edgekey):
    triangles = Face.Triangulate(face, mode=1, silent=True)
    shell = Shell.ByFaces(triangles, tolerance=0.0001, silent=True)
    vertices = Topology.Vertices(shell)
    edges = Topology.Edges(shell)
    g = Graph.ByVerticesEdges(vertices, edges)


    if edgekey=="dist":
        edges = Topology.Edges(face)
        cluster = Cluster.ByTopologies(edges)
        edges = Graph.Edges(g)
        distances = []
        for e in edges:
            dist = Topology.ShortestDistance(e, cluster, silent=True)
            distances.append(dist)
            d = Topology.Dictionary(e)
            d = Dictionary.SetValueAtKey(d, "dist", dist)
            e = Topology.SetDictionary(e, d)

        max_dist = max(distances)
        min_dist = min(distances)
        for e in edges:
            d = Topology.Dictionary(e)
            dist = Dictionary.ValueAtKey(d, "dist")
            dist = (dist-min_dist)/(max_dist-min_dist)
            d = Topology.Dictionary(e)
            d = Dictionary.SetValuesAtKeys(d, ["dist"], [1-dist])
            e = Topology.SetDictionary(e, d)
        
    return g


def agent_creation(gdim,param_dict, scenario, edgekey="length",epoch=None):
    dm=param_dict['dm']
    start_time=param_dict["start_time"]
    end_time=param_dict["end_time"]
    time_step=param_dict["time_step"]

    if epoch:
        agent_sche_df = pickle.load(open(f"{scenario}/schedule_df_{epoch}.pkl","rb"))
    else:
        agent_sche_df = pickle.load(open(f"{scenario}/schedule_df.pkl","rb"))
    
    graph_face = Topology.ByBREPPath(f"{scenario}/{gdim}D/graph_face.brep")

    g = graph_with_edge_distance(graph_face,edgekey)
    no_event = event('no_event',[nan,nan],start_time,end_time,activity_dict["resting"])
    walking_event = event('walking',[nan,nan],start_time,end_time,activity_dict["walking"])

    agents = []
    for agent_name in agent_sche_df['AgentName'].unique():
        sub_df = agent_sche_df[agent_sche_df.AgentName == agent_name]
        event_ls = []
        for i, row in sub_df.iterrows():
            event_ls.append(event(row['Location'],row['Coordinates'], 
                                  row['Start_Time'], row['End_Time'],
                                  activity_dict[row['Activity']]))
        
        agents.append(individual(name=agent_name,infectious=row['Infectious'],
                                 schedule=schedule(name=f"Schedule_{agent_name}", events = event_ls),
                                 mu=row['mu'],dm=dm,eta=row['eta'],
                                 speed=1.5,height=1.8,
                                 edgeKey=edgekey
                                 ))
        

    for t in range(start_time,end_time,time_step):
        for i, agent in enumerate(agents):
            agent.location = agent.get_current_position(t, t-time_step, g)
            # if the agent is inside the geometry
            if agent.event:
                agent.trajectory.append([Vertex.X(agent.location),Vertex.Y(agent.location),agent.height])
                if agent.moving == False:
                    agent.event_list.append(agent.event)
                else:
                    agent.event_list.append(walking_event)
            else:
                agent.event_list.append(no_event)
                agent.trajectory.append([nan,nan,nan])

    total_time_steps = len(range(start_time,end_time,time_step))
    
    # save simulation results
    agent_location_matrix = np.array(list(range(start_time,end_time,time_step)))
    for agent in agents:
        agent_location_matrix = np.vstack([agent_location_matrix,[agent.trajectory[i][0] for i in range(total_time_steps)]])
        agent_location_matrix = np.vstack([agent_location_matrix,[agent.trajectory[i][1] for i in range(total_time_steps)]])
        agent_location_matrix = np.vstack([agent_location_matrix,[agent.trajectory[i][2] for i in range(total_time_steps) ]])

    agent_event_matrix = np.array([])
    for agent in agents:
        agent_event_matrix = np.vstack([agent_event_matrix,[i.name for i in agent.event_list]]) if agent_event_matrix.size else np.array([i.name for i in agent.event_list])
    

    pickle.dump({"agent_location_matrix": agent_location_matrix,
                 "agent_event_matrix": agent_event_matrix
                 },open(f"{scenario}/{gdim}D/agent_location_and_events.pkl",'wb'))
    
    for agent in agents:
        agent.location = None
        agent.path = None
        agent.event = None
    if epoch:
        pickle.dump(agents, open(f"{scenario}/{gdim}D/agents_{epoch}.pkl", "wb"))
    else:
        pickle.dump(agents, open(f"{scenario}/{gdim}D/agents.pkl", "wb"))