"""
 === Introduction ===

   The assignment is broken up into two parts.
   Part A:
        Create a SLAM implementation to process a series of landmark (gem) measurements and movement updates.
        The movements are defined for you so there are no decisions for you to make, you simply process the movements
        given to you.
        Hint: A planner with an unknown number of motions works well with an online version of SLAM.
    Part B:
        Here you will create the action planner for the robot.  The returned actions will be executed with the goal
        being to navigate to and extract a list of needed gems from the environment.  You will earn points by
        successfully extracting the list of gems from the environment. Extraction can only happen if within the
        minimum distance of 0.15.
        Example Actions (more explanation below):
            'move 3.14 1'
            'extract B 1.5 -0.2'
    Note: All of your estimates should be given relative to your robot's starting location.
    Details:
    - Start position
      - The robot will land at an unknown location on the map, however, you can represent this starting location
        as (0,0), so all future robot location estimates will be relative to this starting location.
    - Measurements
      - Measurements will come from gems located throughout the terrain.
        * The format is {'landmark id':{'distance':0.0, 'bearing':0.0, 'type':'D'}, ...}
      - Only gems that have not been collected and are within the horizon distance will return measurements.
    - Movements
      - Action: 'move 1.570963 1.0'
        * The robot will turn counterclockwise 90 degrees and then move 1.0
      - Movements are stochastic due to, well, it being a robot.
      - If max distance or steering is exceeded, the robot will not move.
    - Needed Gems
      - Provided as list of gem types: ['A', 'B', 'L', ...]
      - Although the gem names aren't real, as a convenience there are 26 total names, each represented by an
        upper case letter of the alphabet (ABC...).
      - Action: 'extract'
        * The robot will attempt to extract a specified gem from the current location..
      - When a gem is extracted from the terrain, it no longer exists in the terrain, and thus won't return a
        measurement.
      - The robot must be with 0.15 distance to successfully extract a gem.
      - There may be gems in the environment which are not required to be extracted.
    The robot will always execute a measurement first, followed by an action.
    The robot will have a time limit of 5 seconds to find and extract all of the needed gems.
"""
import random
from collections import defaultdict
from math import *
from typing import Dict, List

from matrix import matrix
from robot import Robot, truncate_angle


class SLAM:
    """Create a basic SLAM module.
    """

    def __init__(self):
        """Initialize SLAM components here.
        """
        self.Omega = None
        self.Xi = None
        self.landmarks = {}
        self.motion_noise = 0.01
        self.measurement_noise = 0.001
        self.r = Robot()
        # self.r.measure_distance_noise = self.measurement_noise
        # self.r.measure_bearing_noise = self.motion_noise
        # self.r.move_distance_noise = 0.01
        # self.r.move_steering_noise = self.motion_noise
        self.r.x = 0
        self.r.y = 0
        self.landmark_counter = 0
        self.steering = 0
        self.mu = []
        self.landmark_type ={}
        self.all_landmarks = {}
        self.landmark_type_ids = defaultdict(list)
        self.dim = 2
        self.landmark_id_type = {}
        self.landmark_map = {}




    # Provided Functions
    def get_coordinates_by_landmark_id(self, landmark_id: str):
        """
        Retrieves the x, y locations for a given landmark

        Args:
            landmark_id: The id for a processed landmark

        Returns:
            the coordinates relative to the robots frame with an initial position of 0.0
        """

        landmark_mu = self.landmarks[landmark_id]
        return self.mu[landmark_mu][0], self.mu[landmark_mu+1][0]

    ######################################################################
    # Reference:  CS-7638, PS6
    # Certain methods in this code refer to the PS6 Online Slam method
    # Referenced methods: process_measurements, process_movement
    # ####################################################################

    def process_measurements(self, measurements: Dict):
        """
        Process a new series of measurements.

        Args:
            measurements: Collection of measurements
                in the format {'landmark id':{'distance':0.0, 'bearing':0.0, 'type':'B'}, ...}

        Returns:
            x, y: current belief in location of the robot
        """
        # print(measurements)
        landmark_counter = 0
        if self.Omega is None:
            self.Omega = matrix()
            self.dim = 2
            self.Omega.zero(self.dim, self.dim)
            self.Omega.value[0][0] = 1.0
            self.Omega.value[1][1] = 1.0

        if self.Xi is None:
            self.Xi = matrix()
            self.Xi.zero(self.dim, 1)
            self.Xi.value[0][0] = 0
            self.Xi.value[1][0] = 0


        for landmark_id, measurement in measurements.items():

            if landmark_id not in self.landmarks.keys():
                l = list(range(0, self.dim))
                self.Omega = self.Omega.expand(self.dim + 2, self.dim + 2, l, l)
                self.Xi = self.Xi.expand(self.dim + 2, 1, l, [0])
                self.dim = self.dim + 2
                self.landmark_id_type[landmark_id] = measurement['type']
                self.landmark_map[landmark_id] = measurement


            bearing = truncate_angle(measurement['bearing'])
            dx = cos(bearing) * measurement['distance']
            dy = sin(bearing) * measurement['distance']

            gem_type = measurement['type']

            measurement = [landmark_counter, dx, dy]

            # print("Landmark counter: ", self.landmark_counter)

            if landmark_id in self.landmarks.keys():
                m = self.landmarks[landmark_id]
            else:
                m = 2 * (1 + len(self.landmarks))
            self.landmarks[landmark_id] = m
            # self.landmark_type[gem_type] = m

            self.landmark_type_ids[gem_type].append(landmark_id)

                # update the information matrix according to  measurement
            for b in range(2):
                # print(m, b)
                self.Omega.value[b][b] += 1.0 / self.measurement_noise
                self.Omega.value[m + b][m + b] += 1.0 / self.measurement_noise
                self.Omega.value[b][m + b] += -1.0 / self.measurement_noise
                self.Omega.value[m + b][b] += -1.0 / self.measurement_noise
                self.Xi.value[b][0] += -measurement[1 + b] / self.measurement_noise
                self.Xi.value[m + b][0] += measurement[1 + b] / self.measurement_noise

            landmark_counter = landmark_counter + 1

        self.mu = self.Omega.inverse() * self.Xi

        # print(self.mu)

        self.r.x = self.mu[0][0]
        self.r.y = self.mu[1][0]

        return self.mu[0][0], self.mu[1][0]

    def process_movement(self, steering: float, distance: float):
        """
        Process a new movement.

        Args:
            steering: amount to turn
            distance: distance to move

        Returns:
            x, y: current belief in location of the robot
        """

        old_x, old_y = self.r.x, self.r.y
        self.r.move(steering, distance)
        dx, dy = self.r.x - old_x, self.r.y - old_y


        l = [0, 1] + list(range(4, self.dim + 2))
        self.Omega = self.Omega.expand(self.dim + 2, self.dim + 2, l, l)
        self.Xi = self.Xi.expand(self.dim + 2, 1, l, [0])

        motion = [dx, dy]

        for b in range(4):
            self.Omega.value[b][b] += 1.0 / self.motion_noise

        for b in range(2):
            self.Omega.value[b][b + 2] += -1.0 / self.motion_noise
            self.Omega.value[b + 2][b] += -1.0 / self.motion_noise
            self.Xi.value[b][0] += -motion[b] / self.motion_noise
            self.Xi.value[b + 2][0] += motion[b] / self.motion_noise


        nl = range(2, len(self.Omega.value))
        a = self.Omega.take([0,1], nl)
        b = self.Omega.take([0,1])
        c = self.Xi.take([0, 1], [0])
        self.Omega = self.Omega.take(nl) - a.transpose() * b.inverse() * a
        self.Xi = self.Xi.take(nl, [0]) - a.transpose() * b.inverse() * c

        self.mu = self.Omega.inverse() * self.Xi

        return self.mu[0][0], self.mu[1][0]

class GemExtractionPlanner:
    """
    Create a planner to navigate the robot to reach and extract all the needed gems from an unknown start position.
    """

    def __init__(self, max_distance: float, max_steering: float):
        """
        Initialize your planner here.

        Args:
            max_distance: the max distance the robot can travel in a single move.
            max_steering: the max steering angle the robot can turn in a single move.
        """
        self.slam = SLAM()
        self.max_distance = max_distance
        self.max_steering = max_steering
        self.min_distance = 0.15
        self.iteration = 0
        self.extract_list = []


        # TODO


    def get_distance(self, landmarkid):
        # get the distance to the gem
        pos = self.slam.landmarks[landmarkid]
        gem_x, gem_y = self.slam.mu[pos][0], self.slam.mu[pos + 1][0]
        distance, bearing = self.slam.r.measure_distance_and_bearing_to((gem_x, gem_y), True)
        bearing = truncate_angle(bearing - self.slam.r.bearing)
        return distance, bearing


    def next_move(self, needed_gems: List[str], measurements: Dict):
        """Next move based on the current set of measurements.
        Args:
            needed_gems: List of gems remaining which still need to be found and extracted.
            measurements: Collection of measurements from gems in the area.
                                {'landmark id': {
                                                    'distance': 0.0,
                                                    'bearing' : 0.0,
                                                    'type'    :'B'
                                                },
                                ...}
        Return: action: str, points_to_plot: dict [optional]
            action (str): next command to execute on the robot.
                allowed:
                    'move 1.570963 1.0'  - Turn left 90 degrees and move 1.0 distance.
                    'extract B 1.5 -0.2' - [Part B] Attempt to extract a gem of type B from your current location.
                                           This will succeed if the specified gem is within the minimum sample distance.
            points_to_plot (dict): point estimates (x,y) to visualize if using the visualization tool [optional]
                            'self' represents the robot estimated position
                            <landmark_id> represents the estimated position for a certain landmark
                format:
                    {
                        'self': (x, y),
                        '<landmark_id_1>': (x1, y1),
                        '<landmark_id_2>': (x2, y2),
                        ....
                    }
        """

        self.iteration += 1
        # print("Iteration: " ,self.iteration , needed_gems)

        # if len(measurements) != 0:
        self.slam.process_measurements(measurements)
        # [print(key,':',value) for key, value in measurements.items()]

        min_distance = 1000
        min_bearing = 0
        min_landmark_id = 0

        for each_landmark in self.slam.landmarks.keys():
            if self.slam.landmark_id_type[each_landmark] in needed_gems:
                # get the distance to the gem
                pos = self.slam.landmarks[each_landmark]
                gem_x, gem_y = self.slam.mu[pos][0], self.slam.mu[pos+1][0]
                distance, bearing = self.slam.r.measure_distance_and_bearing_to((gem_x, gem_y), False)
                bearing = truncate_angle(bearing - self.slam.r.bearing)
                if distance < min_distance:
                    min_distance = distance
                    min_bearing = bearing
                    min_landmark_id = each_landmark


        if min_distance == 1000 and len(self.slam.landmarks) > 0:
            pos = self.slam.landmarks[random.choice(list(self.slam.landmarks.keys()))]
            gem_x, gem_y = self.slam.mu[pos][0], self.slam.mu[pos + 1][0]
            distance, bearing = self.slam.r.measure_distance_and_bearing_to((gem_x, gem_y), False)
            bearing = truncate_angle(bearing - self.slam.r.bearing)
            if distance < min_distance:
                min_distance = distance
                min_bearing = bearing
                min_landmark_id = each_landmark
        # else:
        #     steering = self.slam.r.bearing + 0.785398
        #     action = 'move ' + str(steering) + " " + str(self.max_distance)
        #     self.slam.process_movement(steering, min_distance)
        #     return action

        visualize = True
        vals = {}
        if visualize:
            vals['self'] = (self.slam.r.x, self.slam.r.y)
            for each_landmark, key in self.slam.landmarks.items():
                vals[each_landmark] = self.slam.mu[key][0], self.slam.mu[key + 1][0]

        if len(self.slam.landmarks) > 0 :
            chosen_gem = self.slam.landmark_map[min_landmark_id]['type']
            if min_distance < self.min_distance and chosen_gem in needed_gems:
                # action = 'extract '+ chosen_gem + " "+ str(min_bearing) + " " + str(min_distance)
                action = 'extract ' + chosen_gem + " " + str(vals[min_landmark_id][0]) + " " + str(vals[min_landmark_id][1])
            else:
                min_bearing = max([min_bearing, -self.max_steering])
                min_bearing = min([self.max_steering, min_bearing])
                min_distance = max([min_distance, 0])
                min_distance = min([self.max_distance, min_distance])
                action = 'move ' + str(min_bearing) +" "+ str(min_distance)
                self.slam.process_movement(min_bearing, min_distance)
        else:
            # steering = self.slam.r.bearing + 0.785398
            steering = self.slam.r.bearing + 0.174533
            action = 'move ' + str(steering) + " " + str(self.max_distance)
            self.slam.process_movement(steering, self.max_distance)





        # print("---------------------------------")
        # print(chosen_gem, action, vals[min_landmark_id])
        # print("---------------------------------")
        return action, vals




def who_am_i():
    # Please specify your GT login ID in the whoami variable (ex: jsmith123).
    whoami = 'vgandham3'
    return whoami
