from gurobipy import *
import matplotlib.pyplot as plt
import time
import constructSeNetwork as construct


plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus']=False


class seCSLP:
    # 1. Initialize basic class attributes, read data, and set up model containers
    def __init__(self):
        self.seNodeLst = None  # Space-energy node list Nse, containing corresponding node instances
        self.NodeLst = None  # Space node index list, including super source/sink and physical nodes [0,....7]
        self.super_source = None  # Super source space index, corresponding to an int (0)
        self.super_sink = None  # Super sink space index, corresponding to an int (7)
        self.physicalNodeLst = None  # Physical node space index list [1,....6]
        self.seVehicleArcLst = None  # Vehicle space-energy arc list, corresponding arc instances
        self.scenarioLst = None  # Scenario index list, [0,1,2,3...7]
        self.odDemandLst = None  # OD demand list, containing corresponding OD demand instances
        self.stationConsistencyRhsLst = []  # Station consistency constraint RHS
        self.chargingLogicRhsLst = []  # Charging logic constraint RHS
        self.vehicleRoutingRhsLst = []  # Vehicle flow balance constraint RHS for each OD pair
        self.seNodeNum = None  # Number of space-energy nodes
        self.odNum = None  # Number of OD pairs
        self.M = None
        self.alpha = None
        self.fixed_cost = None
        self.seVehicleArcNum = None  # Number of space-energy arcs
        # Data structure for storing master problem variables
        self.variableYDict = {}

    # 2. Read data and store it in data structures
    # Store network data in the model (built from network, but can also directly read from data files)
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
            self.model = Model('masterProblem')

            # 3.2 Set model parameters and attributes
            # Suppress logging output
            self.model.setParam("OutPutFlag", 0)
            # 3.3 Build master problem
            # Create master problem variable Y, q
            for scenario_index in self.scenarioLst:
                for physicalNode_index in self.physicalNodeLst:
                    self.variableYDict[(scenario_index, physicalNode_index)]= self.model.addVar(vtype=GRB.BINARY, name=f"Y_{scenario_index}_{physicalNode_index}")
            self.q = self.model.addVar(lb= 0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS, name='Q')  # Lower bound is important here
            self.model.update()

            # Define master problem objective function
            obj = LinExpr(0)
            for scenario_index in self.scenarioLst:
                p_s = 1 / (len(self.scenarioLst))
                for node_index in self.physicalNodeLst:
                    coff = (1 - self.alpha) * p_s * self.fixed_cost
                    obj.addTerms(coff, self.variableYDict[(scenario_index, node_index)])
            obj.addTerms(1,self.q)
            self.model.setObjective(obj, sense=GRB.MINIMIZE)
            print("Objective function defined")

            # Create master problem constraints
            # Construction consistency constraint
            for i in self.physicalNodeLst:
                for scenario_index in self.scenarioLst:
                    if scenario_index != self.scenarioLst[0]:
                        expr = self.variableYDict[(scenario_index, i)] - self.variableYDict[(self.scenarioLst[0], i)]
                        self.model.addConstr(expr == 0)

        except GurobiError as e:
            print('Error code' + str(e.errno) + ': ' + str(e))  # errno=0 means no error, other values indicate various types of errors
        except AttributeError as e:
            print('Encountered an attribute error: ' + str(e))


# Build and solve subproblem based on master problem solution
# Inputs: Y_bar from master problem (values), basic network data
# Outputs: subproblem solution, subproblem model
def modelAndSolveSubproblem(Y_barDict, network):
    tic = time.time()
    # Build subproblem with given master problem variable Y_bar
    subproblem = Model("subproblem")
    subproblem.setParam("OutputFlag", 0)
    subproblem.setParam("InfUnbdInfo", 1)

    # Define variables:
    # Step1. Add subproblem decision variable X
    X_dict = {}
    chargingLogicCons = {}  # Charging logic constraints
    vehicleRoutingCons = {}  # Vehicle flow balance constraints for each OD pair

    # Add variables to model according to arc data structure (note: x is set based on arc file, dense)
    for _ in network.seVehicleArcList:
        i = _.from_space
        j = _.to_space
        e = _.from_electricity
        e_ = _.to_electricity
        s = _.scenario
        k = _.odIndex
        X_dict[(s,k,i,j,e,e_)] = subproblem.addVar(vtype=GRB.CONTINUOUS, name=f"X_{s}_{k}_{i}_{j}_{e}_{e_}")
    subproblem.update()

    # Build objective function
    obj = LinExpr(0)  # Linear expression, initial value 0, can use .addTerms(a,x) to add variable x with coefficient a
    for _ in network.seVehicleArcList:
        i = _.from_space
        j = _.to_space
        e = _.from_electricity
        e_ = _.to_electricity
        s = _.scenario
        k = _.odIndex
        d_k = network.odDemandList[k].demand
        arcType = _.arcType
        if arcType != 'physical':
            p_s = 1 / (len(network.scenarioList))
            energyConsumption = e_ - e
            coff = network.alpha * p_s * d_k * energyConsumption
            obj.addTerms(coff, X_dict[(s, k, i, j, e, e_)])
    subproblem.setObjective(obj, sense=GRB.MINIMIZE)

    # Build constraints
    # 0. Charging logic constraint
    num = 0
    for physicalNode_index in network.physicalNodeList:  # i
        for od_index in range(0, len(network.odDemandList)):  # k
            for scenario_index in network.scenarioList:  # s
                expr = 0
                for _ in network.seVehicleArcList:
                    i = _.from_space
                    j = _.to_space
                    e = _.from_electricity
                    e_ = _.to_electricity
                    s = _.scenario
                    k = _.odIndex
                    arcType = _.arcType
                    if s == scenario_index and arcType == 'charging' and i == physicalNode_index and k == od_index:
                        expr += X_dict[(s, k, i, j, e, e_)]
                num += 1
                chargingLogicCons[(physicalNode_index,od_index,scenario_index)] = subproblem.addConstr(expr <= network.M * Y_barDict[(scenario_index, physicalNode_index)], f'C0_{num}')

    # 1-1. Flow balance constraint (source outflow)
    num = 0
    for od_index in range(0, len(network.odDemandList)):  # k
        for scenario_index in network.scenarioList:  # s
            for _ in network.seNodeList:  # I,E
                _index = network.seNodeList.index(_)
                I = _.space
                E = _.electricity
                K = _.odIndex
                if (I, E, K) == (network.super_source, 0, od_index):  # (i,e,k) is source
                    expr1 = 0
                    for flowOutArc in network.seVehicleArcList:  # Arcs flowing out of this node
                        if (I == flowOutArc.from_space) and (E == flowOutArc.from_electricity) and (
                                scenario_index == flowOutArc.scenario) and (K == flowOutArc.odIndex):
                            j = flowOutArc.to_space
                            e_ = flowOutArc.to_electricity
                            expr1 += X_dict[(scenario_index, K, I, j, E, e_)]
                    expr2 = 0
                    for flowInArc in network.seVehicleArcList:  # Arcs flowing into this node
                        if (I == flowInArc.to_space) and (E == flowInArc.to_electricity) and (
                                scenario_index == flowInArc.scenario) and (K == flowInArc.odIndex):
                            j = flowInArc.from_space
                            e_ = flowInArc.from_electricity
                            expr2 += X_dict[(scenario_index, K, j, I, e_, E)]
                    expr = expr1 - expr2
                    num += 1
                    vehicleRoutingCons[(od_index,scenario_index,I,E)] = subproblem.addConstr(expr == 1, f'C1_{num}')

    # 1-2. Flow balance constraint (sink inflow)
    for od_index in range(0, len(network.odDemandList)):  # k
        for scenario_index in network.scenarioList:  # s
            for _ in network.seNodeList:  # I,E
                _index = network.seNodeList.index(_)
                I = _.space
                E = _.electricity
                K = _.odIndex
                if (I, E, K) == (network.super_sink, 0, od_index):  # (i,e,k) is sink
                    expr1 = 0
                    for flowOutArc in network.seVehicleArcList:  # Arcs flowing out of this node
                        if (I == flowOutArc.from_space) and (E == flowOutArc.from_electricity) and (
                                scenario_index == flowOutArc.scenario) and (K == flowOutArc.odIndex):
                            j = flowOutArc.to_space
                            e_ = flowOutArc.to_electricity
                            expr1 += X_dict[(scenario_index, K, I, j, E, e_)]
                    expr2 = 0
                    for flowInArc in network.seVehicleArcList:  # Arcs flowing into this node
                        if (I == flowInArc.to_space) and (E == flowInArc.to_electricity) and (
                                scenario_index == flowInArc.scenario) and (K == flowInArc.odIndex):
                            j = flowInArc.from_space
                            e_ = flowInArc.from_electricity
                            expr2 += X_dict[(scenario_index, K, j, I, e_, E)]
                    expr = expr1 - expr2
                    num += 1
                    vehicleRoutingCons[(od_index,scenario_index,I,E)] = subproblem.addConstr(expr == -1, f'C1_{num}')

    # 1-3. Flow balance constraint (for physical nodes)
    for od_index in range(0, len(network.odDemandList)):  # k
        for S in network.scenarioList:  # s
            for _ in network.seNodeList:  # I,E - constraint scale is 2k+|N_physical|
                _index = network.seNodeList.index(_)
                I = _.space
                E = _.electricity
                K = _.odIndex
                if K == -1:  # Indicates intermediate transport node, not virtual source/sink matching OD
                    expr1 = 0
                    for flowOutArc in network.seVehicleArcList:  # Arcs flowing out of this node

                        if (I == flowOutArc.from_space) and (E == flowOutArc.from_electricity) and (
                                S == flowOutArc.scenario) and (od_index == flowOutArc.odIndex):
                            j = flowOutArc.to_space
                            e_ = flowOutArc.to_electricity
                            expr1 += X_dict.get((S, od_index, I, j, E, e_), 0)
                    expr2 = 0
                    for flowInArc in network.seVehicleArcList:  # Arcs flowing into this node
                        if (I == flowInArc.to_space) and (E == flowInArc.to_electricity) and (
                                S == flowInArc.scenario) and (od_index == flowInArc.odIndex):
                            j = flowInArc.from_space
                            e_ = flowInArc.from_electricity
                            expr2 += X_dict.get((S, od_index, j, I, e_, E), 0)
                    expr = expr1 - expr2
                    num += 1
                    vehicleRoutingCons[(od_index, S, I, E)] = subproblem.addConstr(expr == 0, f'C1_{(S, od_index, I, E)}')

    toc = time.time()

    # Solve dual subproblem to get information (infeasible or bounded solution)
    ticCal = time.time()
    subproblem.optimize()
    tocCal = time.time()
    return X_dict, chargingLogicCons, vehicleRoutingCons, subproblem, toc - tic, tocCal - ticCal


# Benders decomposition
# Inputs: master problem class, initial solution (dictionary), initial bounds, iteration count, network, time limit
# Outputs: subproblem and master problem, bound changes
def bendersDecomposition(mastProblem, initial_yBar, initial_UB,initial_LB,Iteration, network,TimeLimit):
    subproblem = 0
    iter=0
    currentUB = initial_UB
    currentLB = initial_LB
    localUB_lst = [currentUB]
    localLB_lst = [currentLB]
    yBarDict = {}
    iterationTimeCostLst = []  # Record time cost for each iteration
    masterTimeCostLst = []  # Record time cost for each master problem solve
    SPreformulateTimeCostLst = []  # Record time cost for dual subproblem reformulation
    subproblmTimeCostLst = []  # Record time cost for dual subproblem solve
    totalTime = 0

    while (currentUB - currentLB >= 1e-6) and (iter <= Iteration) and (totalTime <= TimeLimit):
        if iter == 0:
            tic_iter = time.time()
            currentLB = initial_LB
            localLB_lst.append(currentLB)  # Initial yBar provides second initial_LB
            X_dict, chargingLogicCons, vehicleRoutingCons,subproblem,reformulateCost,SPcalculateCost = modelAndSolveSubproblem(initial_yBar, network)
            SPreformulateTimeCostLst.append(reformulateCost)
            subproblmTimeCostLst.append(SPcalculateCost)

            if subproblem.status == GRB.INFEASIBLE:  # Subproblem infeasible, add feasibility cut
                currentUB = initial_UB
                localUB_lst.append(currentUB)
                print("Iteration", iter, ": Subproblem infeasible, adding feasibility cut\n")
                feasibleCut = 0
                for scenario_index in network.scenarioList:  # Scenario s=0, 1....
                    for od_index in range(0, len(network.odDemandList)):  # Demand index k_index = 0, 1....
                        feasibleCut += vehicleRoutingCons[(od_index, scenario_index,network.super_source,0)].farkasdual

                for scenario_index in network.scenarioList:  # Scenario s=0, 1....
                    for od_index in range(0, len(network.odDemandList)):  # Demand index k_index = 0, 1....
                        feasibleCut -= vehicleRoutingCons[(od_index, scenario_index,network.super_sink,0)].farkasdual

                for physicalNode_index in network.physicalNodeList:  # i
                    for od_index in range(0, len(network.odDemandList)):  # k
                        for scenario_index in network.scenarioList:  # s
                            feasibleCut += mastProblem.M*mastProblem.variableYDict[(scenario_index, physicalNode_index)]*chargingLogicCons[(physicalNode_index, od_index, scenario_index)].farkasdual

                mastProblem.model.addConstr(feasibleCut >= 0)
                mastProblem.model.update()


            elif subproblem.status == GRB.OPTIMAL:  # Subproblem feasible, add optimality cut
                subObjValue = subproblem.objval
                masterObjValue = 0
                for scenario_index in mastProblem.scenarioLst:
                    p_s = 1/(len(mastProblem.scenarioLst))
                    for physicalNode_index in mastProblem.physicalNodeLst:
                        masterObjValue += initial_yBar[(scenario_index, physicalNode_index)]*network.fixed_cost*p_s*(1-network.alpha)
                currentUB = masterObjValue + subObjValue

                localUB_lst.append(currentUB)
                print("Iteration", iter, ": Subproblem feasible, adding optimality cut\n")
                optimalCut = 0
                for scenario_index in network.scenarioList:  # Scenario s=0, 1....
                    for od_index in range(0, len(network.odDemandList)):  # Demand index k_index = 0, 1....
                        optimalCut += vehicleRoutingCons[(od_index, scenario_index,network.super_source,0)].pi
                for scenario_index in network.scenarioList:  # Scenario s=0, 1....
                    for od_index in range(0, len(network.odDemandList)):  # Demand index k_index = 0, 1....
                        optimalCut -= vehicleRoutingCons[(od_index, scenario_index,network.super_sink,0)].pi
                for physicalNode_index in network.physicalNodeList:  # i
                    for od_index in range(0, len(network.odDemandList)):  # k
                        for scenario_index in network.scenarioList:  # s
                            optimalCut += mastProblem.M*mastProblem.variableYDict[(scenario_index, physicalNode_index)]*chargingLogicCons[(physicalNode_index, od_index, scenario_index)].pi

                mastProblem.model.addConstr(optimalCut <= mastProblem.q)
                mastProblem.model.update()


            yBarDict = {}  # Store/update master problem solution
            tic_master = time.time()
            mastProblem.model.optimize()
            toc_master = time.time()
            print('Master problem solve time:', toc_master - tic_master)
            masterTimeCostLst.append(toc_master - tic_master)

            if mastProblem.model.status == GRB.INFEASIBLE:
                print("Master problem is infeasible! Check the cut")

            # Update master problem variable Y
            for scenario_index in network.scenarioList:
                for physicalNode_index in network.physicalNodeList:
                    yBarDict[(scenario_index, physicalNode_index)] = mastProblem.variableYDict[(scenario_index, physicalNode_index)].x

            toc_iter = time.time()
            iterationTimeCostLst.append(toc_iter - tic_iter)
            totalTime = sum(iterationTimeCostLst)
            iter += 1

        if iter >= 1:  # Starting from first iteration
            tic_iter = time.time()
            currentLB = mastProblem.model.objval
            localLB_lst.append(currentLB)
            X_dict, chargingLogicCons, vehicleRoutingCons, subproblem, reformulateCost, SPcalculateCost = modelAndSolveSubproblem(yBarDict, network)
            SPreformulateTimeCostLst.append(reformulateCost)
            subproblmTimeCostLst.append(SPcalculateCost)

            if subproblem.status == GRB.INFEASIBLE:  # Subproblem infeasible, add feasibility cut
                currentUB = localUB_lst[-1]
                localUB_lst.append(currentUB)
                print("Iteration", iter, ": Subproblem infeasible, adding feasibility cut. Current UB:", currentUB)
                feasibleCut = 0
                for scenario_index in network.scenarioList:  # Scenario s=0, 1....
                    for od_index in range(0, len(network.odDemandList)):  # Demand index k_index = 0, 1....
                        feasibleCut += vehicleRoutingCons[
                            (od_index, scenario_index, network.super_source, 0)].farkasdual
                for scenario_index in network.scenarioList:  # Scenario s=0, 1....
                    for od_index in range(0, len(network.odDemandList)):  # Demand index k_index = 0, 1....
                        feasibleCut -= vehicleRoutingCons[
                            (od_index, scenario_index, network.super_sink, 0)].farkasdual
                for physicalNode_index in network.physicalNodeList:  # i
                    for od_index in range(0, len(network.odDemandList)):  # k
                        for scenario_index in network.scenarioList:  # s
                            feasibleCut += mastProblem.M*mastProblem.variableYDict[(scenario_index, physicalNode_index)] * chargingLogicCons[(physicalNode_index, od_index, scenario_index)].farkasdual
                mastProblem.model.addConstr(feasibleCut >= 0)
                mastProblem.model.update()

            elif subproblem.status == GRB.OPTIMAL:  # Subproblem feasible, add optimality cut
                subObjValue = subproblem.objval
                masterObjValue = 0
                for scenario_index in mastProblem.scenarioLst:
                    p_s = 1 / (len(mastProblem.scenarioLst))
                    for physicalNode_index in mastProblem.physicalNodeLst:
                        masterObjValue += yBarDict[(scenario_index, physicalNode_index)] * network.fixed_cost * p_s * (1 - network.alpha)
                currentUB = masterObjValue + subObjValue
                localUB_lst.append(currentUB)
                print("Iteration", iter, ": Subproblem feasible, adding optimality cut. Current UB:", currentUB)
                optimalCut = 0
                for scenario_index in network.scenarioList:  # Scenario s=0, 1....
                    for od_index in range(0, len(network.odDemandList)):  # Demand index k_index = 0, 1....
                        optimalCut += vehicleRoutingCons[
                            (od_index, scenario_index, network.super_source, 0)].pi
                for scenario_index in network.scenarioList:  # Scenario s=0, 1....
                    for od_index in range(0, len(network.odDemandList)):  # Demand index k_index = 0, 1....
                        optimalCut -= vehicleRoutingCons[(od_index, scenario_index, network.super_sink, 0)].pi
                for physicalNode_index in network.physicalNodeList:  # i
                    for od_index in range(0, len(network.odDemandList)):  # k
                        for scenario_index in network.scenarioList:  # s
                            optimalCut += mastProblem.M*mastProblem.variableYDict[(scenario_index, physicalNode_index)] * chargingLogicCons[(physicalNode_index, od_index, scenario_index)].pi
                mastProblem.model.addConstr(optimalCut <= mastProblem.q)
                mastProblem.model.update()

            yBarDict = {}  # Store/update master problem solution
            tic_master = time.time()
            mastProblem.model.optimize()
            toc_master = time.time()
            masterTimeCostLst.append(toc_master - tic_master)

            if mastProblem.model.status == GRB.INFEASIBLE:
                print("Master problem is infeasible! There is a problem")

            # Update master problem variable Y
            for scenario_index in network.scenarioList:
                for physicalNode_index in network.physicalNodeList:
                    yBarDict[(scenario_index, physicalNode_index)] = mastProblem.variableYDict[(scenario_index, physicalNode_index)].x

            toc_iter = time.time()
            iterationTimeCostLst.append(toc_iter - tic_iter)
            totalTime = sum(iterationTimeCostLst)
            iter += 1

    return subproblem,mastProblem,localUB_lst,localLB_lst,iterationTimeCostLst,masterTimeCostLst,SPreformulateTimeCostLst,subproblmTimeCostLst,yBarDict,iter,totalTime


# Output optimal solution for subproblem and master problem
def report(mastProblem, yBarDict, network):
    mastProblem.model.optimize()
    print("               *** Solution Results ***               ")
    print("Optimal value: %.6f" % mastProblem.model.objval)
    print("Optimal solution:")
    # Display solution
    varLst = mastProblem.model.getVars()
    for _ in varLst:  # Variable Y_s,i
        name = _.varName
        k = name.split('_')
        if k[0] == 'Y' and abs(_.x) > 1e-6:
            s = k[1]
            i = k[2]
            print(" constructY[%d][%d] = %.0f" % (int(s), int(i), _.x))

    print()
    # Rebuild and solve subproblem based on master problem result
    # (In Benders loop, the subproblem lacks a final update, which may cause master and subproblem mismatch)
    subproblem = modelAndSolveSubproblem(yBarDict, network)[3]
    varLst_SP = subproblem.getVars()

    for _ in varLst_SP:  # Variable x_skijee'
        name = _.varName
        k = name.split('_')
        if k[0] == 'X' and abs(_.x) > 1e-6:
            print("TransX[%d][%d][%d][%d][%d][%d] = %.6f" % (int(k[1]), int(k[2]), int(k[3]),int(k[4]),int(k[5]),int(k[6]), abs(_.x)))


# Display upper and lower bound changes
def show(localUB_lst, localLB_lst):
    plt.figure(figsize=(10, 6))

    plt.subplot(1, 2, 1)
    plt.title("Local Bounds (Benders Loop)")
    plt.plot(localUB_lst, color='red', label='Local Upper Bound')
    plt.plot(localLB_lst, color='blue', label='Local Lower Bound')
    plt.xlabel("Iteration")
    plt.ylabel("Bounds")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.title("Global Bounds (Benders Loop)")
    globalUB_lst = []
    globalLB_lst = localLB_lst
    a = []
    for i in range(0, len(localUB_lst)):
        a.append(localUB_lst[i])
        globalUB_lst.append(min(a))
    plt.plot(globalUB_lst, color='red', label='Global Upper Bound')
    plt.plot(globalLB_lst, color='blue', label='Global Lower Bound')
    plt.xlabel("Iteration")
    plt.ylabel("Bounds")
    plt.legend()

    plt.show()


if __name__ == "__main__":
    TimeLimit, initial_UB, initial_LB, Iteration = 7200, 10000, 0, 100000
    se_network = construct.network
    se_network.readSeNode()
    se_network.readSeVehicleArc()
    se_network.readOdDemand()
    mastProblem = seCSLP()
    mastProblem.readData(se_network)
    mastProblem.modeling()
    initial_yBar = {}
    for scenario_index in mastProblem.scenarioLst:
        for physicalNode_index in mastProblem.physicalNodeLst:
            initial_yBar[(scenario_index, physicalNode_index)] = 0

    tic = time.time()
    subproblem, mastProblem, localUB_lst, localLB_lst, iterationTimeCostLst, masterTimeCostLst, SPreformulateTimeCostLst, subproblmTimeCostLst, yBarLst, iter, totalTime = bendersDecomposition(mastProblem, initial_yBar, initial_UB, initial_LB, Iteration, se_network, TimeLimit)
    toc = time.time()
    print("Total computation time:", sum(masterTimeCostLst) + sum(subproblmTimeCostLst))
    print('localUB_lst',localUB_lst)
    print('localLB_lst', localLB_lst)
    report(mastProblem, yBarLst, se_network)
    print(f"Runtime: {toc - tic} seconds")
    show(localUB_lst, localLB_lst)
