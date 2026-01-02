from gurobipy import *
import matplotlib.pyplot as plt
import time
import constructSeNetwork as construct

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# Custom Benders callback to add cuts to the model (master problem), note: external variables must be set in advance
def myCallback(model, where):
    if where == GRB.Callback.MIPSOL:  # Only for feasible integer solutions of the master problem

        '''Pass the Ybar value obtained from current master problem to the subproblem'''
        lowerBound = model.cbGet(GRB.Callback.MIPSOL_OBJBST)  # Current optimal objective value
        model._LowerBoundLst.append(lowerBound)  # Store the objective value of the initial relaxed master problem in the lower bound
        print("Current iteration", model._iter, "master problem solution is", model.cbGet(GRB.Callback.MIPSOL_OBJBST), 
              'current master problem best bound is', model.cbGet(GRB.Callback.MIPSOL_OBJBND))
        if model._iter >= 1:  # In the initial iteration step (_iter=0), no need to pass Ybar to the subproblem as they are already initialized
            # 1. Update subproblem charging logic constraints
            for physicalNode_index in model._physicalNodeLst:  # i
                for od_index in range(0, len(model._odDemandLst)):  # k
                    for scenario_index in model._scenarioLst:  # s
                        model._chargingLogicCons[
                            (physicalNode_index, od_index, scenario_index)].rhs = model._M * model.cbGetSolution(
                            model._variableYDict[(scenario_index, physicalNode_index)])

        '''Solve subproblem, add cuts to master problem based on feasibility'''
        feasibleFlag = 1  # If any subproblem is infeasible, feasibleFlag will become 0
        for subproblemIndex in model._scenarioLst:  # Iterate through subproblems
            model._subproblemDict[subproblemIndex].reset()
            subproblem_tic = time.time()
            model._subproblemDict[subproblemIndex].optimize()
            subproblem_toc = time.time()
            model._subproblemTimeCostLst.append(subproblem_toc - subproblem_tic)  # Store subproblem solving time

            if model._subproblemDict[subproblemIndex].status == GRB.INFEASIBLE:  # Subproblem infeasible, add feasibility cut to master problem
                feasibleFlag = 0
                print("Current iteration", model._iter, f"subproblem {subproblemIndex} is infeasible, adding feasibility cut to master problem\n")
                # Feasibility cut
                lazycut = 0
                for od_index in range(0, len(model._odDemandLst)):  # Demand index k_index = 0, 1....
                    lazycut += model._vehicleRoutingCons[(od_index, subproblemIndex, model._super_source, 0)].FarkasDual

                for od_index in range(0, len(model._odDemandLst)):  # Demand index k_index = 0, 1....
                    lazycut -= model._vehicleRoutingCons[(od_index, subproblemIndex, model._super_sink, 0)].FarkasDual

                for physicalNode_index in model._physicalNodeLst:  # i
                    for od_index in range(0, len(model._odDemandLst)):  # k
                        lazycut += model._M * model._variableYDict[(subproblemIndex, physicalNode_index)] * model._chargingLogicCons[(physicalNode_index, od_index, subproblemIndex)].FarkasDual

                model.cbLazy(lazycut >= 0)
                model.update()

            elif model._subproblemDict[subproblemIndex].status == GRB.OPTIMAL:  # Subproblem has solution, add optimality cut

                print("Current iteration", model._iter, f"subproblem {subproblemIndex} is feasible, adding optimality cut to master problem\n")
                lazycut = 0
                for od_index in range(0, len(model._odDemandLst)):  # Demand index k_index = 0, 1....
                    lazycut += model._vehicleRoutingCons[(od_index, subproblemIndex, model._super_source, 0)].Pi
                for od_index in range(0, len(model._odDemandLst)):  # Demand index k_index = 0, 1....
                    lazycut -= model._vehicleRoutingCons[(od_index, subproblemIndex, model._super_sink, 0)].Pi
                for physicalNode_index in model._physicalNodeLst:  # i
                    for od_index in range(0, len(model._odDemandLst)):  # k
                        lazycut += model._M * model._variableYDict[(subproblemIndex, physicalNode_index)] * model._chargingLogicCons[(physicalNode_index, od_index, subproblemIndex)].Pi

                model.cbLazy(lazycut <= model._variableQDict[subproblemIndex])
                model.update()

            else:
                print('????')
                model.terminate()

        model._iter += 1
        # Update upper and lower bounds
        if feasibleFlag == 0:  # Some subproblem is infeasible
            upperBound = model._UpperBoundLst[-1]
            model._UpperBoundLst.append(upperBound)

        elif feasibleFlag == 1:  # All subproblems are feasible, can update upper bound
            subObjValueTotal = 0

            for subproblemIndex, subproblem in model._subproblemDict.items():  # Iterate through subproblems
                subObjValueTotal += subproblem.objval
            masterObjValue = 0

            for scenario_index in model._scenarioLst:
                p_s = 1 / (len(model._scenarioLst))
                for physicalNode_index in model._physicalNodeLst:
                    masterObjValue += model.cbGetSolution(model._variableYDict[(scenario_index, physicalNode_index)])* model._fixed_cost * p_s * (1 - model._alpha)

            upperBound = masterObjValue + subObjValueTotal
            model._UpperBoundLst.append(upperBound)


class seCSLP():  # This is the model used in the callback above
    # 1. Establish basic class attributes, read data, and create model containers
    def __init__(self, initial_LB, initial_UB, Iteration):

        self.UpperBoundLst = [initial_UB]
        self.LowerBoundLst = [initial_LB]
        self.Iteration = Iteration
        self.seNodeLst = None  # Space-electricity node list Nse, containing corresponding node instances
        self.NodeLst = None  # Space node index list, including super source/sink and physical nodes [0,....7]
        self.super_source = None  # Super source space index, corresponding to an int (0)
        self.super_sink = None  # Super sink space index, corresponding to an int (7)
        self.physicalNodeLst = None  # Physical node space index list [1,....6]
        self.seVehicleArcLst = None  # Vehicle space-electricity arc list, containing corresponding arc instances
        self.scenarioLst = None  # Scenario index list, [0,1,2,3...7]
        self.odDemandLst = None  # OD demand list, containing corresponding OD demand instances
        self.seNodeNum = None  # Number of space-electricity nodes
        self.odNum = None  # Number of OD pairs
        self.M = None
        self.alpha = None
        self.fixed_cost = None
        self.seVehicleArcNum = None  # Number of space-electricity arcs

        # Create data structures to store master problem variables
        self.variableYDict = {}
        self.variableXDict = {}
        self.variableQDict = {}
        # Create data structures to store constraints
        self.stationConsistencyRhsLst = []  # Station consistency constraint RHS
        self.chargingLogicRhsLst = []  # Charging logic constraint RHS
        self.vehicleRoutingRhsLst = []  # Vehicle flow balance constraint RHS for each OD pair
        self.chargingLogicCons = {}  # Charging logic constraints
        self.vehicleRoutingCons = {}  # Vehicle routing constraints
        # Timing attributes, storing subproblem computation time
        self.subproblemTimeCostLst = []

    # 2. Read data and store it in data structures
    # Store network data in the model, can also read directly from data files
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

    # 3. Build model and store model variables and constraints in data structures
    def modeling(self):
        try:
            # 3.1 Declare model
            self.masterProblem = Model('masterProblem')
            self.subproblemDict = {}
            # 3.2 Declare model parameters and attributes
            '''Disable output log'''
            self.masterProblem.setParam("OutPutFlag", 0)
            '''Enable lazy constraint permission for masterProblem'''
            self.masterProblem.setParam('LazyConstraints', 1)
            # 3.3 Build masterProblem
            '''Build master problem variables'''
            for scenario_index in self.scenarioLst:  # s
                for physicalNode_index in self.physicalNodeLst:  # i
                    self.variableYDict[(scenario_index, physicalNode_index)]= self.masterProblem.addVar(vtype=GRB.BINARY, name=f"Y_{scenario_index}_{physicalNode_index}")
            for scenario_index in self.scenarioLst:
                self.variableQDict[(scenario_index)] = self.masterProblem.addVar(lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS,name=f'Q_{scenario_index}')

            '''Build master problem objective function'''
            obj = LinExpr(0)
            for scenario_index in self.scenarioLst:
                p_s = 1 / (len(self.scenarioLst))
                for node_index in self.physicalNodeLst:
                    coff = (1 - self.alpha) * p_s * self.fixed_cost
                    obj.addTerms(coff, self.variableYDict[(scenario_index, node_index)])

            for scenario_index in self.scenarioLst:
                obj.addTerms(1, self.variableQDict[(scenario_index)])

            self.masterProblem.setObjective(obj, sense=GRB.MINIMIZE)

            '''Build master problem constraints'''
            # Construction consistency constraints
            for i in self.physicalNodeLst:
                for scenario_index in self.scenarioLst:
                    if scenario_index != self.scenarioLst[0]:
                        expr = self.variableYDict[(scenario_index, i)] - self.variableYDict[(self.scenarioLst[0], i)]
                        self.masterProblem.addConstr(expr == 0)

            '''Build subproblems'''
            # Build subproblems given master problem variable Y_bar
            for subprobIndex in self.scenarioLst:  # s, scenario index
                self.subproblemDict[subprobIndex] = Model(f"subproblem_{subprobIndex}")
                self.subproblemDict[subprobIndex].setParam("OutputFlag", 0)
                self.subproblemDict[subprobIndex].setParam("InfUnbdInfo", 1)

                '''1. Build and add subproblem decision variable X'''
                # Add variables with corresponding indices to the model based on data structure
                for _ in self.seVehicleArcLst:
                    i = _.from_space
                    j = _.to_space
                    e = _.from_electricity
                    e_ = _.to_electricity
                    s = _.scenario
                    k = _.odIndex
                    if s == subprobIndex:
                        self.variableXDict[(s, k, i, j, e, e_)] = self.subproblemDict[subprobIndex].addVar(vtype=GRB.CONTINUOUS,name=f"X_{s}_{k}_{i}_{j}_{e}_{e_}")
                self.subproblemDict[subprobIndex].update()

                '''2. Build subproblem objective function, Ybar initialized to 0'''
                # Define objective function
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

                '''3. Build subproblem constraints'''
                # 0. Charging logic constraints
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

                # 1-1. Flow balance constraints (outflow from source)
                for od_index in range(0, len(self.odDemandLst)):  # k
                    for _ in self.seNodeLst:  # I,E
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
                            self.vehicleRoutingCons[(od_index,subprobIndex,I,E)] = self.subproblemDict[subprobIndex].addConstr(expr == 1)

                # 1-2. Flow balance constraints (inflow to sink)
                for od_index in range(0, len(self.odDemandLst)):  # k
                    for _ in self.seNodeLst:  # I,E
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

                # 1-3. Flow balance constraints (for physical nodes)
                for od_index in range(0, len(self.odDemandLst)):  # k
                    for _ in self.seNodeLst:  # I,E - constraint scale is 2k+|N_physical|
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

    # Combine with callback to define solving requirements
    def solving(self, TimeLimit):
        # First build the initial master problem and subproblem
        self.modeling()
        # All callbacks are based on the master problem, and callback parameters are for the passed model
        # External variables cannot be directly called, so internal variables based on master problem must be established
        # Only the final Dbar from master problem will be passed to subproblem to calculate x
        self.masterProblem._UpperBoundLst = self.UpperBoundLst
        self.masterProblem._LowerBoundLst = self.LowerBoundLst
        self.masterProblem._iter = 0
        self.masterProblem._Iteration = self.Iteration

        self.masterProblem._seNodeLst= self.seNodeLst
        self.masterProblem._NodeLst= self.NodeLst
        self.masterProblem._super_source= self.super_source
        self.masterProblem._super_sink= self.super_sink
        self.masterProblem._physicalNodeLst= self.physicalNodeLst
        self.masterProblem._seVehicleArcLst= self.seVehicleArcLst
        self.masterProblem._scenarioLst = self.scenarioLst
        self.masterProblem._odDemandLst= self.odDemandLst
        self.masterProblem._seNodeNum= self.seNodeNum
        self.masterProblem._odNum= self.odNum
        self.masterProblem._M= self.M
        self.masterProblem._alpha= self.alpha
        self.masterProblem._fixed_cost= self.fixed_cost
        self.masterProblem._seVehicleArcNum= self.seVehicleArcNum

        # Create data structures to store master problem variables
        self.masterProblem._variableYDict = self.variableYDict
        self.masterProblem._variableXDict = self.variableXDict
        self.masterProblem._variableQDict = self.variableQDict
        # Create data structures to store constraints
        self.masterProblem._stationConsistencyRhsLst = self.stationConsistencyRhsLst
        self.masterProblem._chargingLogicRhsLst = self.chargingLogicRhsLst
        self.masterProblem._vehicleRoutingRhsLst = self.vehicleRoutingRhsLst
        self.masterProblem._chargingLogicCons = self.chargingLogicCons
        self.masterProblem._vehicleRoutingCons = self.vehicleRoutingCons

        # Store subproblem computation time
        self.masterProblem._subproblemTimeCostLst = self.subproblemTimeCostLst
        self.masterProblem._subproblemDict = self.subproblemDict

        # Benders decomposition
        self.masterProblem.setParam('MIPGap', 0.1)
        self.masterProblem.setParam('TimeLimit', TimeLimit)
        master_tic = time.time()
        self.masterProblem.optimize(myCallback)
        master_toc = time.time()

        if master_toc-master_tic < TimeLimit:
            # Update subproblem constraints
            # 0. Update charging logic constraints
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
        print("Optimal solution:")
        # Display solution
        masterProblemVarLst = seCSLP.masterProblem.getVars()
        for _ in masterProblemVarLst:  # Complex variables Y_si
            name = _.varName
            k = name.split('_')
            if k[0] == 'Y' and abs(_.x) > 1e-6:
                print(" ConstructY[%d][%d] = %.0f" % (int(k[1]),int(k[2]), _.x))

        print("Subproblem optimal solution")
        for subprobIndex in seCSLP.scenarioLst:  # s, scenario index
            varLst_SP = seCSLP.subproblemDict[subprobIndex].getVars()
            for _ in varLst_SP:  # Simple variables x(s, k, i, j, e, e_)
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
    initial_yBar = {}
    for scenario_index in seCSLP_case.scenarioLst:
        for physicalNode_index in seCSLP_case.physicalNodeLst:
            initial_yBar[(scenario_index, physicalNode_index)] = 0

    tic = time.time()
    costTime = seCSLP_case.solving(TimeLimit)
    toc = time.time()
    print(f"System running time: {toc - tic} seconds")
    print(f"Master problem computation time: {costTime} seconds")
    print()

    seCSLP_case.report()
