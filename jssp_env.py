"""Gym for implementing JSSP."""

import gymnasium as gym

from input import read_data


class JSSPEnv(gym.Env):
    def __init__(self):
        """Initialize the gym."""

        input_data = read_data()

        #############################################
        # The below print statements are just for your
        # reference. Please feel free to delete them.
        print("\nEquipment:")
        for eq in input_data.equipment.values():
            print(eq)

        print("\nEquipment Availabiliy:")
        for eq in input_data.equipment_availability:
            print(f"\nEquipment: {eq}")
            for availability in input_data.equipment_availability[eq]:
                print(availability)

        print("\nRouting")
        for routing in input_data.routing.values():
            print("routing", routing.id)
            for operation in routing.operations:
                print(operation)

        print("\nOrders")
        for order in input_data.orders:
            print(order)
        #############################################

    def _get_obs(self):
        """Function to get the current observation."""
        pass

    def _get_info(self):
        """Function to get any info from the env."""
        pass

    def reset(self, **kwargs):
        # use _get_obs after implementation
        observation = None
        # use _get_info after implementation
        info = {}

        return observation, info

    def step(self, action: int):
        # use _get_obs after implementation
        observation = None
        reward = 0.0
        terminated = False
        # use _get_info after implementation
        info = {}

        return observation, reward, terminated, False, info


if __name__ == "__main__":
    env = JSSPEnv()
