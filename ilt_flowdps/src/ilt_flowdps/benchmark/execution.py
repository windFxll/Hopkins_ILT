"""Portable execution hooks. Workstation-specific pacing belongs in local launchers."""
def pace(device, *, cooldown=False):
    return None

def paced(model, device):
    return model
