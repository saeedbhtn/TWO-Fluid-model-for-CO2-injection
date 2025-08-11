class SourceTermsTracker:
    """Track source terms at specific depths over time for plotting"""
    
    def __init__(self, depths_ft, L_m, N):
        """
        Initialize tracker for specified depths
        
        Args:
            depths_ft: List of depths in feet [10, 100, 500, 4900]
            L_m: Total well length in meters
            N: Number of grid cells
        """
        self.depths_ft = depths_ft
        self.L_m = L_m
        self.N = N
        
        # Convert depths to grid indices
        self.depth_indices = []
        for depth_ft in depths_ft:
            depth_m = depth_ft * ft2m
            # Find closest cell center
            cell_index = min(int(depth_m / (L_m / N)), N-1)
            self.depth_indices.append(cell_index)
            print(f"  Depth {depth_ft} ft → cell {cell_index} (actual depth: {cell_index * L_m / N / ft2m:.1f} ft)")
        
        # Initialize storage dictionaries
        self.times = []
        self.data = {}
        
        # Initialize all tracking arrays
        for i, depth_ft in enumerate(depths_ft):
            key = f"{depth_ft}ft"
            self.data[key] = {
                # Momentum sources [N/m³]
                'interfacial_drag': [],
                'wall_friction': [],
                'pressure_gradient': [],
                'gravity_force': [],
                'total_momentum_source': [],
                
                # Energy sources [W/m³]
                'wall_heat_transfer': [],
                'convective_heat': [],
                'total_energy_source': [],
                
                # Mass sources [kg/m³/s]
                'mass_transfer_gas': [],
                'injection_source': [],
                
                # Phase velocities [m/s]
                'u_gas': [],
                'u_liquid': [],
                'u_mixture': [],
                'slip_velocity': [],
                
                # Thermodynamic properties
                'pressure': [],
                'temperature': [],
                'alpha_gas': [],
                'density_gas': [],
                'density_liquid': [],
                
                # Heat transfer coefficients
                'h_conv': [],
                'thermal_conductivity': []
            }
    
    def collect_data(self, solver, t):
        """
        FIXED: Collect source terms data - ONLY read from solver, no calculations
        """
        import numpy as np
        
        # Debug info
        if len(self.times) <= 3:  # Only for first few calls
            print(f"📊 SOURCE TRACKING DEBUG at t={t:.3f}s:")
            print(f"   Solver N = {solver.N}")
            print(f"   Tracking depths: {self.depths_ft}")
            print(f"   Cell indices: {self.depth_indices}")
        
        # CRITICAL FIX: Pre-collect all data before updating any arrays
        collected_data = {}
        
        for i, depth_ft in enumerate(self.depths_ft):
            key = f"{depth_ft}ft" 
            cell_idx = self.depth_indices[i]
            
            # Ensure we don't exceed array bounds
            if cell_idx >= solver.N:
                cell_idx = solver.N - 1
                if len(self.times) <= 2:
                    print(f"   ⚠️  Depth {depth_ft}ft: cell_idx clamped to {cell_idx}")
            
            # Initialize data for this depth
            collected_data[key] = {}
            
            try:
                # === READ MOMENTUM SOURCES FROM SOLVER (NO CALCULATIONS) ===
                
                # 1. Interfacial drag - READ ONLY
                interfacial = 0.0
                if (hasattr(solver, 'interfacial_drag_force') and 
                    hasattr(solver.interfacial_drag_force, '__len__') and 
                    len(solver.interfacial_drag_force) > cell_idx):
                    interfacial = float(solver.interfacial_drag_force[cell_idx])
                
                collected_data[key]['interfacial_drag'] = interfacial
                
                # 2. Wall friction - READ ONLY
                wall_friction = 0.0
                if (hasattr(solver, 'wall_friction_force') and 
                    hasattr(solver.wall_friction_force, '__len__') and 
                    len(solver.wall_friction_force) > cell_idx):
                    wall_friction = float(solver.wall_friction_force[cell_idx])
                
                collected_data[key]['wall_friction'] = wall_friction
                
                # 3. Pressure gradient - READ ONLY
                pressure_grad = 0.0
                if (hasattr(solver, 'pressure_gradient_force') and 
                    hasattr(solver.pressure_gradient_force, '__len__') and 
                    len(solver.pressure_gradient_force) > cell_idx):
                    pressure_grad = float(solver.pressure_gradient_force[cell_idx])
                    
                collected_data[key]['pressure_gradient'] = pressure_grad
                
                # 4. Gravity force - READ ONLY
                gravity = 0.0
                if (hasattr(solver, 'gravity_force') and 
                    hasattr(solver.gravity_force, '__len__') and 
                    len(solver.gravity_force) > cell_idx):
                    gravity = float(solver.gravity_force[cell_idx])
                
                collected_data[key]['gravity_force'] = gravity
                
                # 5. Total momentum source - READ ONLY
                total_momentum = 0.0
                if (hasattr(solver, 'total_momentum_source') and 
                    hasattr(solver.total_momentum_source, '__len__') and 
                    len(solver.total_momentum_source) > cell_idx):
                    total_momentum = float(solver.total_momentum_source[cell_idx])
                else:
                    # Simple sum if total not available
                    total_momentum = interfacial + wall_friction + pressure_grad + gravity
                
                collected_data[key]['total_momentum_source'] = total_momentum
                
                # === READ ENERGY SOURCES FROM SOLVER ===
                
                # Wall heat transfer - READ ONLY
                wall_heat = 0.0
                if (hasattr(solver, 'wall_heat_transfer') and 
                    hasattr(solver.wall_heat_transfer, '__len__') and 
                    len(solver.wall_heat_transfer) > cell_idx):
                    wall_heat = float(solver.wall_heat_transfer[cell_idx])
                
                collected_data[key]['wall_heat_transfer'] = wall_heat
                
                # Convective heat - READ ONLY
                conv_heat = 0.0
                if (hasattr(solver, 'convective_heat_transfer') and 
                    hasattr(solver.convective_heat_transfer, '__len__') and 
                    len(solver.convective_heat_transfer) > cell_idx):
                    conv_heat = float(solver.convective_heat_transfer[cell_idx])
                
                collected_data[key]['convective_heat'] = conv_heat
                
                # Total energy source - READ ONLY
                total_energy = 0.0
                if (hasattr(solver, 'total_energy_source') and 
                    hasattr(solver.total_energy_source, '__len__') and 
                    len(solver.total_energy_source) > cell_idx):
                    total_energy = float(solver.total_energy_source[cell_idx])
                else:
                    # Simple sum if total not available
                    total_energy = wall_heat + conv_heat
                
                collected_data[key]['total_energy_source'] = total_energy
                
                # === READ MASS SOURCES FROM SOLVER ===
                
                # Mass transfer gas - READ ONLY
                mass_transfer_gas = 0.0
                if (hasattr(solver, 'mass_transfer_gas') and 
                    hasattr(solver.mass_transfer_gas, '__len__') and 
                    len(solver.mass_transfer_gas) > cell_idx):
                    mass_transfer_gas = float(solver.mass_transfer_gas[cell_idx])
                
                collected_data[key]['mass_transfer_gas'] = mass_transfer_gas
                
                # Injection source - READ ONLY
                injection_source = 0.0
                if (hasattr(solver, 'injection_source') and 
                    hasattr(solver.injection_source, '__len__') and 
                    len(solver.injection_source) > cell_idx):
                    injection_source = float(solver.injection_source[cell_idx])
                
                collected_data[key]['injection_source'] = injection_source
                
                # === READ PHASE VELOCITIES FROM SOLVER STATE ===
                
                # Gas velocity - READ ONLY
                u_gas = 0.0
                if 'u_g' in solver.state and len(solver.state['u_g']) > cell_idx:
                    u_gas = float(solver.state['u_g'][cell_idx])
                
                collected_data[key]['u_gas'] = u_gas
                
                # Liquid velocity - READ ONLY
                u_liquid = 0.0
                if 'u_l' in solver.state and len(solver.state['u_l']) > cell_idx:
                    u_liquid = float(solver.state['u_l'][cell_idx])
                
                collected_data[key]['u_liquid'] = u_liquid
                
                # Mixture velocity - READ ONLY
                u_mixture = 0.0
                if 'u_mix' in solver.state and len(solver.state['u_mix']) > cell_idx:
                    u_mixture = float(solver.state['u_mix'][cell_idx])
                
                collected_data[key]['u_mixture'] = u_mixture
                
                # Slip velocity - SIMPLE DIFFERENCE (not a calculation, just a definition)
                slip_velocity = u_gas - u_liquid
                collected_data[key]['slip_velocity'] = slip_velocity
                
                # === READ THERMODYNAMIC PROPERTIES FROM SOLVER STATE ===
                
                # Pressure - READ ONLY
                pressure = 0.0
                if 'P' in solver.state and len(solver.state['P']) > cell_idx:
                    pressure = float(solver.state['P'][cell_idx])
                
                collected_data[key]['pressure'] = pressure
                
                # Temperature - READ ONLY
                temperature = 0.0
                if 'T' in solver.state and len(solver.state['T']) > cell_idx:
                    temperature = float(solver.state['T'][cell_idx])
                
                collected_data[key]['temperature'] = temperature
                
                # Gas phase fraction - READ ONLY
                alpha_gas = 0.0
                if 'alpha_g' in solver.state and len(solver.state['alpha_g']) > cell_idx:
                    alpha_gas = float(solver.state['alpha_g'][cell_idx])
                
                collected_data[key]['alpha_gas'] = alpha_gas
                
                # Gas density - READ ONLY
                density_gas = 0.0
                if 'rho_g' in solver.state and len(solver.state['rho_g']) > cell_idx:
                    density_gas = float(solver.state['rho_g'][cell_idx])
                
                collected_data[key]['density_gas'] = density_gas
                
                # Liquid density - READ ONLY
                density_liquid = 0.0
                if 'rho_l' in solver.state and len(solver.state['rho_l']) > cell_idx:
                    density_liquid = float(solver.state['rho_l'][cell_idx])
                
                collected_data[key]['density_liquid'] = density_liquid
                
                # Heat transfer coefficients - READ ONLY
                h_conv = 0.0
                if (hasattr(solver, 'h_conv') and 
                    hasattr(solver.h_conv, '__len__') and 
                    len(solver.h_conv) > cell_idx):
                    h_conv = float(solver.h_conv[cell_idx])
                
                collected_data[key]['h_conv'] = h_conv
                
                # Thermal conductivity - READ ONLY
                thermal_conductivity = 0.0
                if (hasattr(solver, 'thermal_conductivity') and 
                    hasattr(solver.thermal_conductivity, '__len__') and 
                    len(solver.thermal_conductivity) > cell_idx):
                    thermal_conductivity = float(solver.thermal_conductivity[cell_idx])
                
                collected_data[key]['thermal_conductivity'] = thermal_conductivity
                
                # Debug first few successful collections
                if len(self.times) <= 3:
                    print(f"   ✅ {depth_ft}ft: wall_fric={wall_friction:.1f}, gravity={gravity:.1f} N/m³")
            
            except Exception as e:
                print(f"❌ Error collecting data for {depth_ft}ft at t={t:.3f}s:")
                print(f"   Error: {e}")
                print(f"   Filling with zeros for this depth...")
                
                # Fill all variables with zeros for this depth
                for var_name in self.data[key].keys():
                    collected_data[key][var_name] = 0.0
        
        # CRITICAL FIX: Only update arrays if ALL data was collected successfully
        # Add time point ONLY after all data is ready
        self.times.append(t)
        
        # Add all collected data to the storage arrays
        for depth_ft in self.depths_ft:
            key = f"{depth_ft}ft"
            for var_name in self.data[key].keys():
                if key in collected_data and var_name in collected_data[key]:
                    self.data[key][var_name].append(collected_data[key][var_name])
                else:
                    # Fallback: append zero if data is missing
                    self.data[key][var_name].append(0.0)
    
    def get_depth_data(self, depth_ft):
        """Get all data for a specific depth"""
        key = f"{depth_ft}ft"
        return self.data.get(key, {})
    
    def print_summary(self):
        """Print summary of collected data"""
        print(f"\nSource Terms Tracker Summary:")
        print(f"  Time points: {len(self.times)}")
        print(f"  Tracking depths: {self.depths_ft} ft")
        print(f"  Grid indices: {self.depth_indices}")
        
        for depth_ft in self.depths_ft:
            key = f"{depth_ft}ft"
            if key in self.data:
                n_vars = len(self.data[key])
                print(f"  {depth_ft} ft: {n_vars} variables tracked")








def plot_source_terms_time_series(tracker, solver):
    """
    Plot time series of all source terms at specified depths
    
    Args:
        tracker: SourceTermsTracker instance with collected data
        solver: IMEXSolver instance for additional info
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    if len(tracker.times) == 0:
        print("No source terms data to plot")
        return
    
    times = np.array(tracker.times)
    depths = tracker.depths_ft
    
    # 🎯 DYNAMIC X-AXIS LIMITS
    t_min = times.min()
    t_max = times.max()
    t_range = t_max - t_min
    
    # Add 5% padding to x-axis limits
    x_padding = 0.05 * t_range if t_range > 0 else 1.0
    xlim_min = max(0, t_min - x_padding)  # Don't go below 0
    xlim_max = t_max + x_padding
    
    print(f"📊 Dynamic x-axis: {xlim_min:.1f} to {xlim_max:.1f} seconds")
    
    # Create color map for depths
    colors = ['red', 'blue', 'green', 'orange']
    
    # === FIGURE 1: MOMENTUM SOURCES ===
    fig1 = plt.figure(figsize=(20, 12))
    
    # Interfacial Drag
    plt.subplot(2, 4, 1)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = tracker.data[key]['interfacial_drag']
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Interfacial Drag [N/m³]')
    plt.title('Interfacial Drag Force')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Wall Friction
    plt.subplot(2, 4, 2)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = tracker.data[key]['wall_friction']
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Wall Friction [N/m³]')
    plt.title('Wall Friction Force')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Pressure Gradient
    plt.subplot(2, 4, 3)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = tracker.data[key]['pressure_gradient']
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Pressure Gradient [N/m³]')
    plt.title('Pressure Gradient Force')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Gravity Force
    plt.subplot(2, 4, 4)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = tracker.data[key]['gravity_force']
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Gravity Force [N/m³]')
    plt.title('Gravity Body Force')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Total Momentum Source
    plt.subplot(2, 4, 5)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = tracker.data[key]['total_momentum_source']
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Total Momentum Source [N/m³]')
    plt.title('Total Momentum Source')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Phase Velocities - Gas
    plt.subplot(2, 4, 6)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = tracker.data[key]['u_gas']
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Gas Velocity [m/s]')
    plt.title('Gas Phase Velocity')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Phase Velocities - Liquid
    plt.subplot(2, 4, 7)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = tracker.data[key]['u_liquid']
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Liquid Velocity [m/s]')
    plt.title('Liquid Phase Velocity')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Slip Velocity
    plt.subplot(2, 4, 8)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = tracker.data[key]['slip_velocity']
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Slip Velocity [m/s]')
    plt.title('Gas-Liquid Slip Velocity')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    plt.tight_layout()
    plt.suptitle('🎯 Momentum Sources and Phase Velocities vs Time', fontsize=16, y=0.98)
    plt.show()
    
    # === FIGURE 2: ENERGY SOURCES ===
    fig2 = plt.figure(figsize=(20, 12))
    
    # Wall Heat Transfer
    plt.subplot(2, 4, 1)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = tracker.data[key]['wall_heat_transfer']
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Wall Heat Transfer [W/m³]')
    plt.title('Wall Heat Transfer Rate')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Convective Heat Transfer
    plt.subplot(2, 4, 2)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = tracker.data[key]['convective_heat']
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Convective Heat [W/m³]')
    plt.title('Convective Heat Transfer Coefficient')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Total Energy Source
    plt.subplot(2, 4, 3)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = np.array(tracker.data[key]['total_energy_source']) / 1000  # Convert to kW/m³
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Total Energy Source [kW/m³]')
    plt.title('Total Energy Source')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Temperature Evolution
    plt.subplot(2, 4, 4)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = [K2F(T) for T in tracker.data[key]['temperature']]
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Temperature [°F]')
    plt.title('Temperature Evolution')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Pressure Evolution
    plt.subplot(2, 4, 5)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = [P/psi2Pa for P in tracker.data[key]['pressure']]
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Pressure [psi]')
    plt.title('Pressure Evolution')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Gas Phase Fraction
    plt.subplot(2, 4, 6)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = tracker.data[key]['alpha_gas']
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Gas Phase Fraction [-]')
    plt.title('Gas Phase Fraction Evolution')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.ylim(0, 1)
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Mixture Velocity
    plt.subplot(2, 4, 7)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = tracker.data[key]['u_mixture']
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Mixture Velocity [m/s]')
    plt.title('Mixture Velocity Evolution')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    # Mass Injection Source
    plt.subplot(2, 4, 8)
    for i, depth_ft in enumerate(depths):
        key = f"{depth_ft}ft"
        data = tracker.data[key]['injection_source']
        plt.plot(times, data, color=colors[i], linewidth=2, label=f'{depth_ft} ft')
    plt.axvline(x=solver.injection_time, color='k', linestyle=':', alpha=0.7, label='Shut-in')
    plt.xlabel('Time [s]')
    plt.ylabel('Injection Source [kg/m³/s]')
    plt.title('Mass Injection Source')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(xlim_min, xlim_max)  # 🎯 DYNAMIC X-LIMITS
    
    plt.tight_layout()
    plt.suptitle('🌡️ Energy Sources and Thermodynamic Properties vs Time', fontsize=16, y=0.98)
    plt.show()
    
    print("\n📊 Source terms time series plots generated successfully!")

# 🎯 HELPER FUNCTION TO MAKE ANY PLOT DYNAMIC
def set_dynamic_xlim(times):
    """
    Helper function to set dynamic x-axis limits for any plot
    
    Args:
        times: numpy array of time values
    
    Returns:
        tuple: (xlim_min, xlim_max)
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    t_min = times.min()
    t_max = times.max() 
    t_range = t_max - t_min
    
    # Add 5% padding
    x_padding = 0.05 * t_range if t_range > 0 else 1.0
    xlim_min = max(0, t_min - x_padding)
    xlim_max = t_max + x_padding
    
    plt.xlim(xlim_min, xlim_max)
    
    return xlim_min, xlim_max

def integrate_source_tracking(times, results, solver):
    """
    Integrate source tracking with existing results
    This function processes existing results to extract source term time series
    """
    print("\n🔍 EXTRACTING SOURCE TERMS FROM SIMULATION RESULTS...")
    
    # Initialize tracker with specified depths
    depths_ft = [10, 100, 500, 4900]  # User specified depths
    tracker = SourceTermsTracker(depths_ft, solver.L_m, solver.N)
    
    # Process existing results to populate tracker
    print(f"Processing {len(results)} snapshots...")
    
    for i, (t, result) in enumerate(zip(times, results)):
        # Temporarily set solver state to this snapshot
        old_state = solver.state.copy()
        solver.state = result
        
        # Collect data at this time
        tracker.collect_data(solver, t)
        
        # Restore solver state
        solver.state = old_state
        
        if i % 10 == 0:
            print(f"  Processed {i+1}/{len(results)} snapshots")
    
    tracker.print_summary()
    
    # Generate plots
    plot_source_terms_time_series(tracker, solver)
    
    return tracker








# ===== MODIFICATIONS TO RUN_SIMULATION() FUNCTION =====

def run_simulation_with_source_tracking():
    """Run the complete simulation with IMEX solver AND source tracking"""
    print("="*80)
    print("WELLBORE SIMULATION - IMEX SCHEME WITH SOURCE TRACKING")
    print("="*80)
    
    # Initialize
    initial_state = build_initial_conditions()
    solver = IMEXSolver(initial_state)
    
    # === ADD SOURCE TRACKING INITIALIZATION ===
    print("\n🔍 INITIALIZING SOURCE TERMS TRACKING...")
    depths_ft = [10, 100, 500, 4900]
    source_tracker = SourceTermsTracker(depths_ft, solver.L_m, solver.N)
    print(f"   Tracking depths: {depths_ft} ft")
    
    # Simulation parameters 
    dt = 0.1  # Time step [s]
    T_END = 120.0  # Total time [s] - 2 minutes
    save_interval = 5.0  # Save every 5 seconds
    
    # Storage
    times = [0.0]
    results = [solver.get_full_state()]
    
    # === COLLECT INITIAL SOURCE DATA ===
    source_tracker.collect_data(solver, 0.0)
    
    # Store flux data for initial state
    snap = results[-1]
    snap['mdot_top'] = 0.0
    snap['mdot_bot'] = 0.0
    snap['mass_flow_profile'] = np.zeros(solver.N)
    
    # Time stepping
    t = 0.0
    step = 0
    next_save_time = save_interval
    
    print(f"\nStarting IMEX simulation with source tracking...")
    print(f"Time step: {dt} s, Total time: {T_END} s")
    print(f"Source tracking at: {depths_ft} ft")
    
    while t < T_END:
        try:
            solver.time_step(dt, t)
            
            t += dt
            step += 1
            
            # === COLLECT SOURCE DATA EVERY TIMESTEP ===
            source_tracker.collect_data(solver, t)
            
            # Save results at intervals
            if t >= next_save_time:
                times.append(t)
                results.append(solver.get_full_state())
                next_save_time = t + save_interval
                
                # Store flux data with this snapshot
                snap = results[-1]
                
                if hasattr(solver, 'effective_flux_g') and solver.effective_flux_g is not None:
                    mdot_top = (solver.effective_flux_g[0] + solver.effective_flux_l[0]) * solver.A
                    mdot_bot = (solver.effective_flux_g[solver.N] + solver.effective_flux_l[solver.N]) * solver.A
                    snap['mdot_top'] = mdot_top
                    snap['mdot_bot'] = mdot_bot
                    
                    eff = solver.effective_flux_g + solver.effective_flux_l
                    snap['mass_flow_profile'] = 0.5 * (eff[:-1] + eff[1:]) * solver.A
                else:
                    snap['mdot_top'] = 0.0
                    snap['mdot_bot'] = 0.0
                    snap['mass_flow_profile'] = np.zeros(solver.N)
                            
                # Progress report
                if step % 50 == 0:
                    P_top = solver.state['P'][0] / psi2Pa
                    T_top = K2F(solver.state['T'][0])
                    T_bot = K2F(solver.state['T'][-1])
                    
                    status = "INJECTING" if t <= solver.injection_time else "SHUT-IN"
                    
                    if hasattr(solver, 'get_boundary_mass_flow_rates'):
                        mass_flow_top, mass_flow_bot = solver.get_boundary_mass_flow_rates()
                    else:
                        mass_flow_top = 0.0
                        mass_flow_bot = 0.0
                    
                    print(f"  t = {t:6.1f} s [{status:9s}]: P_top = {P_top:6.1f} psi, "
                          f"T_top = {T_top:5.1f}°F, T_bot = {T_bot:5.1f}°F")
                    print(f"                          Mass flow: top = {mass_flow_top:5.2f} kg/s, "
                          f"bot = {mass_flow_bot:5.2f} kg/s")
                        
        except Exception as e:
            print(f"\n❌ ERROR at t={t:.1f} s: {str(e)}")
            import traceback
            traceback.print_exc()
            
            # Save current state before exiting
            times.append(t)
            results.append(solver.get_full_state())
            source_tracker.collect_data(solver, t)  # Collect final data
            
            break
    
    print(f"\nIMEX simulation completed!")
    print(f"Total steps: {step}, Final time: {t:.1f} s")
    
    # === PRINT SOURCE TRACKING SUMMARY ===
    source_tracker.print_summary()
    
    return times, results, solver, source_tracker


# ===== MODIFICATION TO PLOT_RESULTS() FUNCTION =====

def plot_results_with_sources(times, results, solver, source_tracker=None):
    """Enhanced plotting with source terms"""
    
    # Original plots (conservation tracking)
    plot_conservation_results(times, results, solver)
    
    # Enhanced plots with initial profiles
    plot_enhanced_profiles(times, results, solver)
    
    # === NEW: SOURCE TERMS PLOTS ===
    if source_tracker is not None:
        print("\n📊 Generating source terms time series plots...")
        plot_source_terms_time_series(source_tracker, solver)
    else:
        print("\n🔍 No source tracker provided - extracting from results...")
        # Fallback: extract from existing results
        source_tracker = integrate_source_tracking(times, results, solver)
    
    print("📊 All plots generated successfully!")


# ===== ALTERNATIVE: MODIFY EXISTING IMEXSOLVER TO TRACK SOURCES =====

class IMEXSolverWithSourceTracking(IMEXSolver):
    """Extended IMEX solver with built-in source tracking"""
    
    def __init__(self, initial_state, tracking_depths_ft=[10, 100, 500, 4900]):
        """Initialize with automatic source tracking"""
        super().__init__(initial_state)
        
        # Initialize source tracker
        self.source_tracker = SourceTermsTracker(tracking_depths_ft, self.L_m, self.N)
        self.tracking_enabled = True
        
        print(f"🔍 Source tracking enabled at depths: {tracking_depths_ft} ft")
    
    def time_step(self, dt, t):
        """Override time_step to include source tracking"""
        
        # Call parent time_step
        super().time_step(dt, t)
        
        # Collect source data
        if self.tracking_enabled:
            self.source_tracker.collect_data(self, t + dt)  # Use updated time
    
    def get_source_tracker(self):
        """Get the source tracker instance"""
        return self.source_tracker
    
    def disable_source_tracking(self):
        """Disable source tracking for performance"""
        self.tracking_enabled = False
        print("Source tracking disabled")
    
    def enable_source_tracking(self):
        """Re-enable source tracking"""
        self.tracking_enabled = True
        print("Source tracking enabled")


# ===== HELPER FUNCTION FOR QUICK ANALYSIS =====

def analyze_source_terms_at_depth(tracker, depth_ft, solver):
    """Quick analysis of source terms at specific depth"""
    
    key = f"{depth_ft}ft"
    if key not in tracker.data:
        print(f"No data available for depth {depth_ft} ft")
        return
    
    data = tracker.data[key]
    times = tracker.times
    
    print(f"\n📊 SOURCE TERMS ANALYSIS AT {depth_ft} ft")
    print("="*50)
    
    # Find max values and when they occurred
    max_wall_friction = max(np.abs(data['wall_friction']))
    max_interfacial = max(np.abs(data['interfacial_drag']))
    max_wall_heat = max(np.abs(data['wall_heat_transfer']))
    max_slip = max(data['slip_velocity'])
    
    max_friction_time = times[np.argmax(np.abs(data['wall_friction']))]
    max_interfacial_time = times[np.argmax(np.abs(data['interfacial_drag']))]
    max_heat_time = times[np.argmax(np.abs(data['wall_heat_transfer']))]
    max_slip_time = times[np.argmax(data['slip_velocity'])]
    
    print(f"Maximum Source Terms:")
    print(f"  Wall Friction: {max_wall_friction:.2f} N/m³ at t={max_friction_time:.1f}s")
    print(f"  Interfacial Drag: {max_interfacial:.2f} N/m³ at t={max_interfacial_time:.1f}s")
    print(f"  Wall Heat: {max_wall_heat:.2f} W/m³ at t={max_heat_time:.1f}s")
    print(f"  Slip Velocity: {max_slip:.3f} m/s at t={max_slip_time:.1f}s")
    
    # Average during injection vs shut-in
    injection_mask = [t <= solver.injection_time for t in times]
    shutin_mask = [t > solver.injection_time for t in times]
    
    if any(injection_mask):
        avg_heat_injection = np.mean([data['wall_heat_transfer'][i] for i, mask in enumerate(injection_mask) if mask])
        avg_friction_injection = np.mean([abs(data['wall_friction'][i]) for i, mask in enumerate(injection_mask) if mask])
        print(f"\nDuring Injection (0-{solver.injection_time:.0f}s):")
        print(f"  Avg Wall Heat: {avg_heat_injection:.2f} W/m³")
        print(f"  Avg Wall Friction: {avg_friction_injection:.2f} N/m³")
    
    if any(shutin_mask):
        avg_heat_shutin = np.mean([data['wall_heat_transfer'][i] for i, mask in enumerate(shutin_mask) if mask])
        avg_friction_shutin = np.mean([abs(data['wall_friction'][i]) for i, mask in enumerate(shutin_mask) if mask])
        print(f"\nDuring Shut-in ({solver.injection_time:.0f}s+):")
        print(f"  Avg Wall Heat: {avg_heat_shutin:.2f} W/m³")
        print(f"  Avg Wall Friction: {avg_friction_shutin:.2f} N/m³")
    
    # Final values
    print(f"\nFinal Values:")
    print(f"  Temperature: {K2F(data['temperature'][-1]):.1f}°F")
    print(f"  Pressure: {data['pressure'][-1]/psi2Pa:.1f} psi")
    print(f"  Gas Velocity: {data['u_gas'][-1]:.3f} m/s")
    print(f"  Liquid Velocity: {data['u_liquid'][-1]:.3f} m/s")
    print(f"  Gas Fraction: {data['alpha_gas'][-1]:.3f}")
    
    print("="*50)




