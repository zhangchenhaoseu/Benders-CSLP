from gurobipy import *
import matplotlib.pyplot as plt
import time
import constructSeNetwork as construct

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# Custom Benders callback to add cuts to the master problem
def myCallback(model, where):
    if where == GRB.Callback.MIPSOL:

        # Pass the current Ybar solution from master problem to subproblem
        print("Current iteration", model._iter, "master problem solution is", model.cbGet(GRB.Callback.MIPSOL_OBJBST),
              'current master problem best bound is', model.cbGet(GRB.Callback.MIPSOL_OBJBND))
        if model._iter >= 1:
            # 1. Update subproblem charging logic constraints
            for physicalNode_index in model._physicalNodeLst:  # i
                for od_index in range(0, len(model._odDemandLst)):  # k
                    for scenario_index in model._scenarioLst:  # s
                        model._chargingLogicCons[
                            (physicalNode_index, od_index, scenario_index)].rhs = model._M * model.cbGetSolution(
                            model._variableYDict[(scenario_index, physicalNode_index)])
            # 2. Update interior point
            for key, val in model._yKernalDict.items():
                model._yKernalDict[key] = 0.5 * (val + model.cbGetSolution(model._variableYDict[key]))

        # Solve subproblems and add cuts based on feasibility
        feasibleFlag = 1  # If any subproblem is infeasible, feasibleFlag becomes 0
        for subproblemIndex in model._scenarioLst:  # Iterate over subproblems
            model._subproblemDict[subproblemIndex].reset()
            subproblem_tic = time.time()
            model._subproblemDict[subproblemIndex].optimize()
            subproblem_toc = time.time()
            model._subproblemTimeCostLst.append(subproblem_toc - subproblem_tic)

            if model._subproblemDict[subproblemIndex].status == GRB.INFEASIBLE:  # Subproblem infeasible, add feasibility cut
                feasibleFlag = 0
                print("Current iteration", model._iter, f"subproblem {subproblemIndex} infeasible, adding extreme point based feasibility cut\n")
                # Feasibility cut
                lazycut_extreme = 0
                for od_index in range(0, len(model._odDemandLst)):  # k = 0, 1...
                    lazycut_extreme += model._vehicleRoutingCons[(od_index, subproblemIndex, model._super_source, 0)].FarkasDual

                for od_index in range(0, len(model._odDemandLst)):  # k = 0, 1...
                    lazycut_extreme -= model._vehicleRoutingCons[(od_index, subproblemIndex, model._super_sink, 0)].FarkasDual

                for physicalNode_index in model._physicalNodeLst:  # i
                    for od_index in range(0, len(model._odDemandLst)):  # k
                        lazycut_extreme += model._M * model._variableYDict[(subproblemIndex, physicalNode_index)] * model._chargingLogicCons[(physicalNode_index, od_index, subproblemIndex)].FarkasDual

                model.cbLazy(lazycut_extreme >= 0)
                model.update()

            elif model._subproblemDict[subproblemIndex].status == GRB.OPTIMAL:  # Subproblem optimal, add optimality cut

                print("Current iteration", model._iter, f"subproblem {subproblemIndex} feasible, adding extreme point based optimality cut\n")
                # Optimality cut
                lazycut_extreme = 0
                for od_index in range(0, len(model._odDemandLst)):  # k = 0, 1...
                    lazycut_extreme += model._vehicleRoutingCons[
                        (od_index, subproblemIndex, model._super_source, 0)].Pi

                for od_index in range(0, len(model._odDemandLst)):  # k = 0, 1...
                    lazycut_extreme -= model._vehicleRoutingCons[
                        (od_index, subproblemIndex, model._super_sink, 0)].Pi

                for physicalNode_index in model._physicalNodeLst:  # i
                    for od_index in range(0, len(model._odDemandLst)):  # k
                        lazycut_extreme += model._M * model._variableYDict[(subproblemIndex, physicalNode_index)] * model._chargingLogicCons[(physicalNode_index, od_index, subproblemIndex)].Pi

                model.cbLazy(lazycut_extreme <= model._variableQDict[subproblemIndex])
                model.update()

            else:
                print('Extreme point subproblem status abnormal')
                model.terminate()

            # ========================== Solve interior point subproblem and generate cuts =======================
            print("Solving interior point subproblem...")
            # Update subproblem constraints
            # 1. Update charging logic constraints

            for physicalNode_index in model._physicalNodeLst:  # i
                for od_index in range(0, len(model._odDemandLst)):  # k
                    model._stableChargingLogicCons[(physicalNode_index, od_index, subproblemIndex)].rhs = model._M * model._yKernalDict[(subproblemIndex, physicalNode_index)]

            # Solve auxiliary stabilized subproblem and update constraint multipliers
            model._stableSubproblemDict[subproblemIndex].reset()
            model._stableSubproblemDict[subproblemIndex].optimize()

            # Interior point subproblem infeasible, add feasibility cut
            if model._stableSubproblemDict[subproblemIndex].status == GRB.INFEASIBLE:
                print("Current iteration", model._iter, "interior point subproblem infeasible")
                print("Adding interior point based feasibility cut...\n")
                lazycut_interior = 0
                for od_index in range(0, len(model._odDemandLst)):  # k = 0, 1...
                    lazycut_interior += model._stableVehicleRoutingCons[(od_index, subproblemIndex, model._super_source, 0)].FarkasDual
                for od_index in range(0, len(model._odDemandLst)):  # k = 0, 1...
                    lazycut_interior -= model._stableVehicleRoutingCons[(od_index, subproblemIndex, model._super_sink, 0)].FarkasDual
                for physicalNode_index in model._physicalNodeLst:  # i
                    for od_index in range(0, len(model._odDemandLst)):  # k
                        lazycut_interior += model._M * model._variableYDict[(subproblemIndex, physicalNode_index)] * model._stableChargingLogicCons[(physicalNode_index, od_index, subproblemIndex)].FarkasDual
                model.cbLazy(lazycut_interior >= 0)
                model.update()

            elif model._stableSubproblemDict[subproblemIndex].status == GRB.OPTIMAL:
                # Interior point subproblem feasible, add optimality cut
                print("Current iteration", model._iter, "interior point subproblem feasible")
                print("Adding interior point based optimality cut...\n")
                lazycut_interior = 0
                for od_index in range(0, len(model._odDemandLst)):  # k = 0, 1...
                    lazycut_interior += model._stableVehicleRoutingCons[(od_index, subproblemIndex, model._super_source, 0)].Pi
                for od_index in range(0, len(model._odDemandLst)):  # k = 0, 1...
                    lazycut_interior -= model._stableVehicleRoutingCons[(od_index, subproblemIndex, model._super_sink, 0)].Pi
                for physicalNode_index in model._physicalNodeLst:  # i
                    for od_index in range(0, len(model._odDemandLst)):  # k
                        lazycut_interior += model._M * model._variableYDict[(subproblemIndex, physicalNode_index)] * model._stableChargingLogicCons[(physicalNode_index, od_index, subproblemIndex)].Pi
                model.cbLazy(lazycut_interior <= model._variableQDict[subproblemIndex])
                model.update()
            else:
                print('Interior point subproblem status abnormal')

        model._iter += 1


class seCSLP():
    # 1. Initialize basic class attributes, read data, create model containers
    def __init__(self, initial_LB, initial_UB, Iteration):

        self.UpperBoundLst = [initial_UB]
        self.LowerBoundLst = [initial_LB]
        self.Iteration = Iteration
        self.seNodeLst = None  # Space-energy node list Nse, contains node instances
        self.NodeLst = None  # Spatial node index list, including super source/sink and physical nodes [0,...7]
        self.super_source = None  # Super source spatial index, corresponds to an int (0)
        self.super_sink = None  # Super sink spatial index, corresponds to an int (7)
        self.physicalNodeLst = None  # Physical node spatial index list [1,...6]
        self.seVehicleArcLst = None  # Vehicle space-energy arc list, contains arc instances
        self.scenarioLst = None  # Scenario index list [0,1,2,3...7]
        self.odDemandLst = None  # OD demand list, contains OD demand instances
        self.seNodeNum = None  # Number of space-energy nodes
        self.odNum = None  # Number of OD pairs
        self.M = None
        self.alpha = None
        self.fixed_cost = None
        self.seVehicleArcNum = None  # Number of space-energy arcs

        # Data structures for master problem variables
        self.variableYDict = {}
        self.variableXDict = {}
        self.variableQDict = {}
        self.yKernalDict = {}
        # Data structures for constraints
        self.stationConsistencyRhsLst = []  # Station consistency constraint RHS
        self.chargingLogicRhsLst = []  # Charging logic constraint RHS
        self.vehicleRoutingRhsLst = []  # Vehicle flow balance constraint RHS for each OD pair
        self.chargingLogicCons = {}  # Charging logic constraints
        self.vehicleRoutingCons = {}  # Vehicle routing constraints
        self.stableChargingLogicCons = {}  # Charging logic constraints for stable subproblem
        self.stableVehicleRoutingCons = {}  # Vehicle routing constraints for stable subproblem
        # Timing attribute for subproblem computation time
        self.subproblemTimeCostLst = []

    # 2. Read data and store in data structures
    def readData(self, network):
        self.seNodeLst = network.seNodeList
        self.NodeLst = network.NodeList
        self.super_source = network.super_source
        self.super_sink = network.super_sink
        self.physicalNodeLst = network.physicalNodeList
        self.seVehicleArcLst = network.seVehicleArcList
        self.scenarioLst = network.scenarioList
        self.odDemandLst = network.odDemandList
        self.M = network.M
        self.alpha = network.alpha
        self.fixed_cost = network.fixed_cost
        self.seNodeNum = len(self.seNodeLst)
        self.odNum = len(self.odDemandLst)
        self.seVehicleArcNum = len(self.seVehicleArcLst)

        for i in self.physicalNodeLst:
            for s in self.scenarioLst:
                if s != self.scenarioLst[0]:
                    self.stationConsistencyRhsLst.append(0)

        for i in self.physicalNodeLst:  # i
            for k in range(0, len(self.odDemandLst)):  # k
                for s in self.scenarioLst:  # s
                    self.chargingLogicRhsLst.append(0)

        for od_index in range(0, len(self.odDemandLst)):  # k
            for scenario_index in self.scenarioLst:  # s
                for _ in self.seNodeLst:
                    I = _.space
                    E = _.electricity
                    K = _.odIndex
                    if (I, E, K) == (self.super_source, 0, od_index):  # (i,e,k) is source
                        self.vehicleRoutingRhsLst.append(1)

        for od_index in range(0, len(self.odDemandLst)):  # k
            for scenario_index in self.scenarioLst:  # s
                for _ in self.seNodeLst:
                    I = _.space
                    E = _.electricity
                    K = _.odIndex
                    if (I, E, K) == (network.super_sink, 0, od_index):  # (i,e,k) is sink
                        self.vehicleRoutingRhsLst.append(-1)

        for od_index in range(0, len(self.odDemandLst)):  # k
            for scenario_index in self.scenarioLst:  # s
                for _ in self.seNodeLst:
                    I = _.space
                    E = _.electricity
                    K = _.odIndex
                    if K == -1:  # (i,e,k) is intermediate physical node
                        self.vehicleRoutingRhsLst.append(0)

    # 3. Build model, store variables and constraints in data structures
    def modeling(self):
        try:
            # 3.1 Declare model
            self.masterProblem = Model('masterProblem')
            self.subproblemDict = {}
            # 3.2 Set model parameters
            # Disable log output
            self.masterProblem.setParam("OutPutFlag", 0)
            # Enable lazy constraint permission for masterProblem
            self.masterProblem.setParam('LazyConstraints', 1)

            # 3.3 Build masterProblem
            # Create master problem variables
            for scenario_index in self.scenarioLst:  # s
                for physicalNode_index in self.physicalNodeLst:  # i
                    self.variableYDict[(scenario_index, physicalNode_index)] = self.masterProblem.addVar(vtype=GRB.BINARY, name=f"Y_{scenario_index}_{physicalNode_index}")
                    self.yKernalDict[(scenario_index, physicalNode_index)] = 1  # Must be interior point
            for scenario_index in self.scenarioLst:
                self.variableQDict[(scenario_index)] = self.masterProblem.addVar(lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS, name=f'Q_{scenario_index}')

            # Create master problem objective function
            obj = LinExpr(0)
            for scenario_index in self.scenarioLst:
                p_s = 1 / (len(self.scenarioLst))
                for node_index in self.physicalNodeLst:
                    coff = (1 - self.alpha) * p_s * self.fixed_cost
                    obj.addTerms(coff, self.variableYDict[(scenario_index, node_index)])

            for scenario_index in self.scenarioLst:
                obj.addTerms(1, self.variableQDict[(scenario_index)])

            self.masterProblem.setObjective(obj, sense=GRB.MINIMIZE)

            # Create master problem constraints
            # Station consistency constraints
            for i in self.physicalNodeLst:
                for scenario_index in self.scenarioLst:
                    if scenario_index != self.scenarioLst[0]:
                        expr = self.variableYDict[(scenario_index, i)] - self.variableYDict[(self.scenarioLst[0], i)]
                        self.masterProblem.addConstr(expr == 0)

            # Build subproblems
            for subprobIndex in self.scenarioLst:  # s, scenario index
                self.subproblemDict[subprobIndex] = Model(f"subproblem_{subprobIndex}")
                self.subproblemDict[subprobIndex].setParam("OutputFlag", 0)
                self.subproblemDict[subprobIndex].setParam("InfUnbdInfo", 1)

                # 1. Create and add subproblem decision variables X
                for _ in self.seVehicleArcLst:
                    i = _.from_space
                    j = _.to_space
                    e = _.from_electricity
                    e_ = _.to_electricity
                    s = _.scenario
                    k = _.odIndex
                    if s == subprobIndex:
                        self.variableXDict[(s, k, i, j, e, e_)] = self.subproblemDict[subprobIndex].addVar(vtype=GRB.CONTINUOUS, name=f"X_{s}_{k}_{i}_{j}_{e}_{e_}")
                self.subproblemDict[subprobIndex].update()

                # 2. Create subproblem objective function, Ybar initialized to 0
                obj = LinExpr(0)
                for _ in self.seVehicleArcLst:
                    i = _.from_space
                    j = _.to_space
                    e = _.from_electricity
                    e_ = _.to_electricity
                    s = _.scenario
                    k = _.odIndex
                    d_k = self.odDemandLst[k].demand
                    arcType = _.arcType
                    if arcType != 'physical' and s == subprobIndex:
                        p_s = 1 / (len(self.scenarioLst))
                        energyConsumption = e_ - e
                        coff = self.alpha * p_s * d_k * energyConsumption
                        obj.addTerms(coff, self.variableXDict[(s, k, i, j, e, e_)])
                self.subproblemDict[subprobIndex].setObjective(obj, sense=GRB.MINIMIZE)

                # 3. Create subproblem constraints
                # Charging logic constraints
                for physicalNode_index in self.physicalNodeLst:  # i
                    for od_index in range(0, len(self.odDemandLst)):  # k
                        expr = 0
                        for _ in self.seVehicleArcLst:
                            i = _.from_space
                            j = _.to_space
                            e = _.from_electricity
                            e_ = _.to_electricity
                            s = _.scenario
                            k = _.odIndex
                            arcType = _.arcType
                            if s == subprobIndex and arcType == 'charging' and i == physicalNode_index and k == od_index:
                                expr += self.variableXDict[(s, k, i, j, e, e_)]
                        yValue = 0
                        self.chargingLogicCons[(physicalNode_index, od_index, subprobIndex)] = self.subproblemDict[subprobIndex].addConstr(expr <= self.M * yValue)

                # Flow balance constraints (source outflow)
                for od_index in range(0, len(self.odDemandLst)):  # k
                    for _ in self.seNodeLst:  # I, E
                        _index = self.seNodeLst.index(_)
                        I = _.space
                        E = _.electricity
                        K = _.odIndex
                        if (I, E, K) == (self.super_source, 0, od_index):  # (i,e,k) is source
                            expr1 = 0
                            for flowOutArc in self.seVehicleArcLst:  # Arcs flowing out of this node
                                if (I == flowOutArc.from_space) and (E == flowOutArc.from_electricity) and (subprobIndex == flowOutArc.scenario) and (K == flowOutArc.odIndex):
                                    j = flowOutArc.to_space
                                    e_ = flowOutArc.to_electricity
                                    expr1 += self.variableXDict[(subprobIndex, K, I, j, E, e_)]
                            expr2 = 0
                            for flowInArc in self.seVehicleArcLst:  # Arcs flowing into this node
                                if (I == flowInArc.to_space) and (E == flowInArc.to_electricity) and (
                                            subprobIndex == flowInArc.scenario) and (K == flowInArc.odIndex):
                                    j = flowInArc.from_space
                                    e_ = flowInArc.from_electricity
                                    expr2 += self.variableXDict[(subprobIndex, K, j, I, e_, E)]
                            expr = expr1 - expr2
                            self.vehicleRoutingCons[(od_index, subprobIndex, I, E)] = self.subproblemDict[subprobIndex].addConstr(expr == 1)

                # Flow balance constraints (sink inflow)
                for od_index in range(0, len(self.odDemandLst)):  # k
                    for _ in self.seNodeLst:  # I, E
                        _index = self.seNodeLst.index(_)
                        I = _.space
                        E = _.electricity
                        K = _.odIndex
                        if (I, E, K) == (self.super_sink, 0, od_index):  # (i,e,k) is sink
                            expr1 = 0
                            for flowOutArc in self.seVehicleArcLst:  # Arcs flowing out of this node
                                if (I == flowOutArc.from_space) and (E == flowOutArc.from_electricity) and (subprobIndex == flowOutArc.scenario) and (K == flowOutArc.odIndex):
                                    j = flowOutArc.to_space
                                    e_ = flowOutArc.to_electricity
                                    expr1 += self.variableXDict[(subprobIndex, K, I, j, E, e_)]
                            expr2 = 0
                            for flowInArc in self.seVehicleArcLst:  # Arcs flowing into this node
                                if (I == flowInArc.to_space) and (E == flowInArc.to_electricity) and (
                                            subprobIndex == flowInArc.scenario) and (K == flowInArc.odIndex):
                                    j = flowInArc.from_space
                                    e_ = flowInArc.from_electricity
                                    expr2 += self.variableXDict[(subprobIndex, K, j, I, e_, E)]
                            expr = expr1 - expr2
                            self.vehicleRoutingCons[(od_index, subprobIndex, I, E)] = self.subproblemDict[subprobIndex].addConstr(expr == -1)

                # Flow balance constraints (for physical nodes)
                for od_index in range(0, len(self.odDemandLst)):  # k
                    for _ in self.seNodeLst:  # I, E
                        _index = self.seNodeLst.index(_)
                        I = _.space
                        E = _.electricity
                        K = _.odIndex
                        if K == -1:  # Intermediate transport node, not virtual source/sink matching OD
                            expr1 = 0
                            for flowOutArc in self.seVehicleArcLst:  # Arcs flowing out of this node
                                if (I == flowOutArc.from_space) and (E == flowOutArc.from_electricity) and (subprobIndex == flowOutArc.scenario) and (od_index == flowOutArc.odIndex):
                                    j = flowOutArc.to_space
                                    e_ = flowOutArc.to_electricity
                                    expr1 += self.variableXDict.get((subprobIndex, od_index, I, j, E, e_), 0)
                            expr2 = 0
                            for flowInArc in self.seVehicleArcLst:  # Arcs flowing into this node
                                if (I == flowInArc.to_space) and (E == flowInArc.to_electricity) and (subprobIndex == flowInArc.scenario) and (od_index == flowInArc.odIndex):
                                    j = flowInArc.from_space
                                    e_ = flowInArc.from_electricity
                                    expr2 += self.variableXDict.get((subprobIndex, od_index, j, I, e_, E), 0)
                            expr = expr1 - expr2
                            self.vehicleRoutingCons[(od_index, subprobIndex, I, E)] = self.subproblemDict[subprobIndex].addConstr(expr == 0)

        except GurobiError as e:
            print('Error code' + str(e.errno) + ': ' + str(e))
        except AttributeError as e:
            print('Encountered an attribute error: ' + str(e))

    # Build stabilized subproblem with given Ykernal
    def modelingStableProblem(self, Ykernal):
        try:
            self.stableSubproblemDict = {}
            # Build subproblems with Ykernal
            for subprobIndex in self.scenarioLst:  # s, scenario index
                self.stableSubproblemDict[subprobIndex] = Model(f"stableSubproblem_{subprobIndex}")
                self.stableSubproblemDict[subprobIndex].setParam("OutputFlag", 0)
                self.stableSubproblemDict[subprobIndex].setParam("InfUnbdInfo", 1)

                X_stableVar = {}

                # 1. Create and add subproblem decision variables X
                for _ in self.seVehicleArcLst:
                    i = _.from_space
                    j = _.to_space
                    e = _.from_electricity
                    e_ = _.to_electricity
                    s = _.scenario
                    k = _.odIndex
                    if s == subprobIndex:
                        X_stableVar[(s, k, i, j, e, e_)] = self.stableSubproblemDict[subprobIndex].addVar(vtype=GRB.CONTINUOUS, name=f"X_{s}_{k}_{i}_{j}_{e}_{e_}")
                self.stableSubproblemDict[subprobIndex].update()

                # 2. Create subproblem objective function, Ybar = Ykernal
                obj = LinExpr(0)
                for _ in self.seVehicleArcLst:
                    i = _.from_space
                    j = _.to_space
                    e = _.from_electricity
                    e_ = _.to_electricity
                    s = _.scenario
                    k = _.odIndex
                    d_k = self.odDemandLst[k].demand
                    arcType = _.arcType
                    if arcType != 'physical' and s == subprobIndex:
                        p_s = 1 / (len(self.scenarioLst))
                        energyConsumption = e_ - e
                        coff = self.alpha * p_s * d_k * energyConsumption
                        obj.addTerms(coff, X_stableVar[(s, k, i, j, e, e_)])
                self.stableSubproblemDict[subprobIndex].setObjective(obj, sense=GRB.MINIMIZE)

                # 3. Create subproblem constraints
                # Charging logic constraints
                for physicalNode_index in self.physicalNodeLst:  # i
                    for od_index in range(0, len(self.odDemandLst)):  # k
                        expr = 0
                        for _ in self.seVehicleArcLst:
                            i = _.from_space
                            j = _.to_space
                            e = _.from_electricity
                            e_ = _.to_electricity
                            s = _.scenario
                            k = _.odIndex
                            arcType = _.arcType
                            if s == subprobIndex and arcType == 'charging' and i == physicalNode_index and k == od_index:
                                expr += X_stableVar[(s, k, i, j, e, e_)]
                        yValue = Ykernal[(subprobIndex, physicalNode_index)]
                        self.stableChargingLogicCons[(physicalNode_index, od_index, subprobIndex)] = self.stableSubproblemDict[subprobIndex].addConstr(expr <= self.M * yValue)

                # Flow balance constraints (source outflow)
                for od_index in range(0, len(self.odDemandLst)):  # k
                    for _ in self.seNodeLst:  # I, E
                        _index = self.seNodeLst.index(_)
                        I = _.space
                        E = _.electricity
                        K = _.odIndex
                        if (I, E, K) == (self.super_source, 0, od_index):  # (i,e,k) is source
                            expr1 = 0
                            for flowOutArc in self.seVehicleArcLst:  # Arcs flowing out of this node
                                if (I == flowOutArc.from_space) and (E == flowOutArc.from_electricity) and (subprobIndex == flowOutArc.scenario) and (K == flowOutArc.odIndex):
                                    j = flowOutArc.to_space
                                    e_ = flowOutArc.to_electricity
                                    expr1 += X_stableVar[(subprobIndex, K, I, j, E, e_)]
                            expr2 = 0
                            for flowInArc in self.seVehicleArcLst:  # Arcs flowing into this node
                                if (I == flowInArc.to_space) and (E == flowInArc.to_electricity) and (
                                            subprobIndex == flowInArc.scenario) and (K == flowInArc.odIndex):
                                    j = flowInArc.from_space
                                    e_ = flowInArc.from_electricity
                                    expr2 += X_stableVar[(subprobIndex, K, j, I, e_, E)]
                            expr = expr1 - expr2
                            self.stableVehicleRoutingCons[(od_index, subprobIndex, I, E)] = self.stableSubproblemDict[subprobIndex].addConstr(expr == 1)

                # Flow balance constraints (sink inflow)
                for od_index in range(0, len(self.odDemandLst)):  # k
                    for _ in self.seNodeLst:  # I, E
                        _index = self.seNodeLst.index(_)
                        I = _.space
                        E = _.electricity
                        K = _.odIndex
                        if (I, E, K) == (self.super_sink, 0, od_index):  # (i,e,k) is sink
                            expr1 = 0
                            for flowOutArc in self.seVehicleArcLst:  # Arcs flowing out of this node
                                if (I == flowOutArc.from_space) and (E == flowOutArc.from_electricity) and (subprobIndex == flowOutArc.scenario) and (K == flowOutArc.odIndex):
                                    j = flowOutArc.to_space
                                    e_ = flowOutArc.to_electricity
                                    expr1 += X_stableVar[(subprobIndex, K, I, j, E, e_)]
                            expr2 = 0
                            for flowInArc in self.seVehicleArcLst:  # Arcs flowing into this node
                                if (I == flowInArc.to_space) and (E == flowInArc.to_electricity) and (
                                            subprobIndex == flowInArc.scenario) and (K == flowInArc.odIndex):
                                    j = flowInArc.from_space
                                    e_ = flowInArc.from_electricity
                                    expr2 += X_stableVar[(subprobIndex, K, j, I, e_, E)]
                            expr = expr1 - expr2
                            self.stableVehicleRoutingCons[(od_index, subprobIndex, I, E)] = self.stableSubproblemDict[subprobIndex].addConstr(expr == -1)

                # Flow balance constraints (for physical nodes)
                for od_index in range(0, len(self.odDemandLst)):  # k
                    for _ in self.seNodeLst:  # I, E
                        _index = self.seNodeLst.index(_)
                        I = _.space
                        E = _.electricity
                        K = _.odIndex
                        if K == -1:  # Intermediate transport node, not virtual source/sink matching OD
                            expr1 = 0
                            for flowOutArc in self.seVehicleArcLst:  # Arcs flowing out of this node

                                if (I == flowOutArc.from_space) and (E == flowOutArc.from_electricity) and (subprobIndex == flowOutArc.scenario) and (od_index == flowOutArc.odIndex):
                                    j = flowOutArc.to_space
                                    e_ = flowOutArc.to_electricity
                                    expr1 += X_stableVar.get((subprobIndex, od_index, I, j, E, e_), 0)
                            expr2 = 0
                            for flowInArc in self.seVehicleArcLst:  # Arcs flowing into this node
                                if (I == flowInArc.to_space) and (E == flowInArc.to_electricity) and (subprobIndex == flowInArc.scenario) and (od_index == flowInArc.odIndex):
                                    j = flowInArc.from_space
                                    e_ = flowInArc.from_electricity
                                    expr2 += X_stableVar.get((subprobIndex, od_index, j, I, e_, E), 0)
                            expr = expr1 - expr2

                            self.stableVehicleRoutingCons[(od_index, subprobIndex, I, E)] = self.stableSubproblemDict[subprobIndex].addConstr(expr == 0)

        except GurobiError as e:
            print('Error code' + str(e.errno) + ': ' + str(e))
        except AttributeError as e:
            print('Encountered an attribute error: ' + str(e))

    # Solve with callback
    def solving(self, TimeLimit):
        # Build initial master and subproblems
        self.modeling()
        # All callbacks are based on master problem; external variables cannot be directly accessed
        # Only the final Dbar from master problem is passed to subproblem to compute x
        self.masterProblem._UpperBoundLst = self.UpperBoundLst
        self.masterProblem._LowerBoundLst = self.LowerBoundLst
        self.masterProblem._iter = 0
        self.masterProblem._Iteration = self.Iteration

        self.masterProblem._seNodeLst = self.seNodeLst
        self.masterProblem._NodeLst = self.NodeLst
        self.masterProblem._super_source = self.super_source
        self.masterProblem._super_sink = self.super_sink
        self.masterProblem._physicalNodeLst = self.physicalNodeLst
        self.masterProblem._seVehicleArcLst = self.seVehicleArcLst
        self.masterProblem._scenarioLst = self.scenarioLst
        self.masterProblem._odDemandLst = self.odDemandLst
        self.masterProblem._seNodeNum = self.seNodeNum
        self.masterProblem._odNum = self.odNum
        self.masterProblem._M = self.M
        self.masterProblem._alpha = self.alpha
        self.masterProblem._fixed_cost = self.fixed_cost
        self.masterProblem._seVehicleArcNum = self.seVehicleArcNum
        self.masterProblem._yKernalDict = self.yKernalDict

        # Data structures for master problem variables
        self.masterProblem._variableYDict = self.variableYDict
        self.masterProblem._variableXDict = self.variableXDict
        self.masterProblem._variableQDict = self.variableQDict
        # Data structures for constraints
        self.masterProblem._stationConsistencyRhsLst = self.stationConsistencyRhsLst
        self.masterProblem._chargingLogicRhsLst = self.chargingLogicRhsLst
        self.masterProblem._vehicleRoutingRhsLst = self.vehicleRoutingRhsLst
        self.masterProblem._chargingLogicCons = self.chargingLogicCons
        self.masterProblem._vehicleRoutingCons = self.vehicleRoutingCons
        self.masterProblem._stableChargingLogicCons = self.stableChargingLogicCons
        self.masterProblem._stableVehicleRoutingCons = self.stableVehicleRoutingCons

        # Store subproblem computation time
        self.masterProblem._subproblemTimeCostLst = self.subproblemTimeCostLst
        self.masterProblem._subproblemDict = self.subproblemDict
        self.masterProblem._stableSubproblemDict = self.stableSubproblemDict

        # Benders decomposition
        self.masterProblem.setParam('MIPGap', 0.1)
        self.masterProblem.setParam('TimeLimit', TimeLimit)
        master_tic = time.time()
        self.masterProblem.optimize(myCallback)
        master_toc = time.time()

        if master_toc - master_tic < TimeLimit:
            # Update subproblem constraints
            # Update charging logic constraints
            for physicalNode_index in self.physicalNodeLst:  # i
                for od_index in range(0, len(self.odDemandLst)):  # k
                    for scenario_index in self.scenarioLst:  # s
                        self.chargingLogicCons[(physicalNode_index, od_index, scenario_index)].rhs = self.M * self.variableYDict[(scenario_index, physicalNode_index)].x

            for subprobIndex in self.scenarioLst:  # s, scenario index
                self.subproblemDict[subprobIndex].optimize()

        return master_toc - master_tic

    # Display solution results
    def report(seCSLP):
        print("               *** Solution Results ***               ")
        print("Optimal value: %.6f" % seCSLP.masterProblem.objval)
        masterProblemVarLst = seCSLP.masterProblem.getVars()
        for _ in masterProblemVarLst:
            name = _.varName
            k = name.split('_')
            if k[0] == 'Y' and abs(_.x) > 1e-6:
                print(" ConstructY[%d][%d] = %.0f" % (int(k[1]), int(k[2]), _.x))
               
        print("Subproblem optimal solution:")
        for subprobIndex in seCSLP.scenarioLst:  # s, scenario index
            varLst_SP = seCSLP.subproblemDict[subprobIndex].getVars()
            for _ in varLst_SP:
                name = _.varName
                k = name.split('_')
                if k[0] == 'X' and abs(_.x) > 1e-6 and int(k[1]) == subprobIndex:
                    print("TransX[%d][%d][%d][%d][%d][%d] = %.6f" % (int(k[1]), int(k[2]), int(k[3]), int(k[4]), int(k[5]), int(k[6]), abs(_.x)))



if __name__ == "__main__":
    TimeLimit, initial_UB, initial_LB, Iteration = 7200, 10000, 0, 100000
    se_network = construct.network
    se_network.readSeNode()
    se_network.readSeVehicleArc()
    se_network.readOdDemand()

    seCSLP_case = seCSLP(initial_LB, initial_UB, Iteration)
    seCSLP_case.readData(se_network)
    seCSLP_case.modeling()

    yKernal = {}
    for scenario_index in seCSLP_case.scenarioLst:
        for physicalNode_index in seCSLP_case.physicalNodeLst:
            yKernal[(scenario_index, physicalNode_index)] = 1
    seCSLP_case.modelingStableProblem(yKernal)

    initial_yBar = {}
    for scenario_index in seCSLP_case.scenarioLst:
        for physicalNode_index in seCSLP_case.physicalNodeLst:
            initial_yBar[(scenario_index, physicalNode_index)] = 0

    tic = time.time()
    costTime = seCSLP_case.solving(TimeLimit)
    toc = time.time()
    print(f"System runtime: {toc - tic} seconds")
    print(f"Master problem computation time: {costTime} seconds")
    print()

    seCSLP_case.report()
