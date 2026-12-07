import numpy as np

def make_prism(in_angle = None, apex_angles=None, fixed_value = 'height', first_prism_orientation = 'bottom', radius = 0., is_square = True, d=0.):
    """
    Create a prism with specified apex angles and materials.

    Args:
        in_angle (float): The input angle in radians.
        apex_angles (list of float): List of apex angles in degrees.
        fixed_value (str): The fixed value for the prism ('height' or 'side').
        first_prism_orientation (str): Orientation of the first prism apex angle ('bottom' or 'top').
        radius (float): Radius of the fixed height or side.
        is_square (bool): Whether the prism surfaces are square or not.
        d (float): Distance from the first surface to the origin

    Returns:
        dict: A dictionary representing the prism with its properties.
    """
    if apex_angles is not None:
        n = len(apex_angles) 
    else:
        raise ValueError("apex_angles must be provided")
 

    if first_prism_orientation == 'bottom':
        coef_or = -1
    else:
        coef_or = 1

    if in_angle is None:
        in_angle = - coef_or*np.power(-1, len(apex_angles)//2)*apex_angles[len(apex_angles)//2]/2
        for i_a, a in enumerate(apex_angles[:len(apex_angles)//2]):
            in_angle += - coef_or*np.power(-1, i_a)*a

    new_angles = [in_angle] + apex_angles

    for i in range(n):
        new_angles[i+1] = new_angles[i+1] - new_angles[i]

    new_angles = np.array(new_angles)   

    if fixed_value == 'height':
        #d_prism_length = radius*(np.sum(np.tan(new_angles*np.pi/180)) + np.sum(np.tan(new_angles[1:-1]*np.pi/180))).item()      # Length of the prism

        prism_setup = []

        for i in range(n+1):
            surface = {
                'type': 'XYPolynomial',
                'params': {
                    'J': 1,
                    'ai': [0, 0, (coef_or*np.power(-1, i)*np.tan(new_angles[i]*np.pi/180.)).item()],
                },
                'd': (radius*(np.sum(np.abs(np.tan(new_angles[i-1:i+1]*np.pi/180.))))).item() if i > 0 else d,
                'R': radius,
                'is_square': is_square
            }
            prism_setup.append(surface)
    
    elif fixed_value == 'side':
        #d_prism_length = fixed_value*(np.sum(np.sin(new_angles*np.pi/180))).item()      # Length of the prism

        prism_setup = []

        for i in range(n+1):
            surface = {
                'type': 'XYPolynomial',
                'params': {
                    'J': 1,
                    'ai': [0, 0, (coef_or*np.power(-1, i)*np.tan(new_angles[i]*np.pi/180.)).item()],
                },
                'd': (radius*(np.sum(np.abs(np.sin(new_angles[i-1:i+1]*np.pi/180.))))).item() if i > 0 else d,
                'R': (radius*np.cos(new_angles[i]*np.pi/180)).item(),
                'is_square': is_square
            }
            prism_setup.append(surface)
    else:
        raise ValueError("fixed_value must be either 'height' or 'side'")
    
    return prism_setup


if __name__ == "__main__":
    prism = make_prism(in_angle=5.1, apex_angles=[29.238, 2*23.930, 29.238], fixed_value='height', first_prism_orientation='bottom', radius=12., is_square=True)
    for surface in prism:
        print(surface)

    # prism = make_prism(in_angle=30., apex_angles=[60.], fixed_value='side', first_prism_orientation='top', radius=12., is_square=True)
    # for surface in prism:
    #     print(surface)