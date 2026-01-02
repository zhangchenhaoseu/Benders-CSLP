from gurobipy import *
import matplotlib.pyplot as plt
import time
import constructSeNetwork as construct


plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus']=False


class seCSLP:
    def __init__(self):
        self.seNodeLst = None
        self.NodeLst = None
        self.super_source = None
        self.super_sink = None
        self.physicalNodeLst = None
        self.seVehicleArcLst = None
        self.scenarioLst = None
        self.odDemandLst = None
        self.stationConsistencyRhsLst = []
        self.chargingLogicRhsLst = []
        self.vehicleRoutingRhsLst = []
        self.seNodeNum = None
        self.odNum = None
        self.M = None
        self.alpha = None
        self.fixed_cost = None
        self.seVehicleArcNum = None
        self.variableYDict = {}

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

        for i in self.physicalNodeLst:
            for k in range(0, len(self.odDemandLst)):
                for s in self.scenarioLst:
                    self.chargingLogicRhsLst.append(0)

        for od_index in range(0, len(self.odDemandLst)):
            for scenario_index in self.scenarioLst:
                for _ in self.seNodeLst:
                    I = _.space
                    E = _.electricity
                    K = _.odIndex
                    if (I, E, K) == (self.super_source, 0, od_index):
                        self.vehicleRoutingRhsLst.append(1)

        for od_index in range(0, len(self.odDemandLst)):
            for scenario_index in self.scenarioLst:
                for _ in self.seNodeLst:
                    I = _.space
                    E = _.electricity
                    K = _.odIndex
                    if (I, E, K) == (network.super_sink, 0, od_index):
                        self.vehicleRoutingRhsLst.append(-1)

        for od_index in range(0, len(self.odDemandLst)):
            for scenario_index in self.scenarioLst:
                for _ in self.seNodeLst:
                    I = _.space
                    E = _.electricity
                    K = _.odIndex
                    if K == -1:
                        self.vehicleRoutingRhsLst.append(0)

    def modeling(self):
        try:
            self.model = Model('masterProblem')
            self.model.setParam("OutPutFlag", 0)
            
            # Create master problem variables Y and Q
            for scenario_index in self.scenarioLst:
                for physicalNode_index in self.physicalNodeLst:
                    self.variableYDict[(scenario_index, physicalNode_index)]= self.model.addVar(vtype=GRB.BINARY, name=f"Y_{scenario_index}_{physicalNode_index}")
            self.q = self.model.addVar(lb= 0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS, name='Q')
            self.model.update()

            # Define objective function
            obj = LinExpr(0)
            for scenario_index in self.scenarioLst:
                p_s = 1 / (len(self.scenarioLst))
                for node_index in self.physicalNodeLst:
                    coff = (1 - self.alpha) * p_s * self.fixed_cost
                    obj.addTerms(coff, self.variableYDict[(scenario_index, node_index)])
            obj.addTerms(1,self.q)
            self.model.setObjective(obj, sense=GRB.MINIMIZE)
            print("Objective function defined")

            # Construction consistency constraints
            for i in self.physicalNodeLst:
                for scenario_index in self.scenarioLst:
                    if scenario_index != self.scenarioLst[0]:
                        expr = self.variableYDict[(scenario_index, i)] - self.variableYDict[(self.scenarioLst[0], i)]
                        self.model.addConstr(expr == 0)

        except GurobiError as e:
            print('Error code' + str(e.errno) + ': ' + str(e))
        except AttributeError as e:
            print('Encountered an attribute error: ' + str(e))


def modelAndSolveSubproblem(Y_barDict, network):
    """
    Build and solve subproblem (aggregate across all scenarios)
    """
    tic = time.time()
    subproblem = Model("subproblem")
    subproblem.setParam("OutputFlag", 0)
    subproblem.setParam("InfUnbdInfo", 1)

    X_dict = {}
    chargingLogicCons = {}
    vehicleRoutingCons = {}

    # Add subproblem decision variables X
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
    obj = LinExpr(0)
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
    # Charging logic constraint
    num = 0
    for physicalNode_index in network.physicalNodeList:
        for od_index in range(0, len(network.odDemandList)):
            for scenario_index in network.scenarioList:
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

    # Flow balance constraint (source)
    num = 0
    for od_index in range(0, len(network.odDemandList)):
        for scenario_index in network.scenarioList:
            for _ in network.seNodeList:
                _index = network.seNodeList.index(_)
                I = _.space
                E = _.electricity
                K = _.odIndex
                if (I, E, K) == (network.super_source, 0, od_index):
                    expr1 = 0
                    for flowOutArc in network.seVehicleArcList:
                        if (I == flowOutArc.from_space) and (E == flowOutArc.from_electricity) and (
                                scenario_index == flowOutArc.scenario) and (K == flowOutArc.odIndex):
                            j = flowOutArc.to_space
                            e_ = flowOutArc.to_electricity
                            expr1 += X_dict[(scenario_index, K, I, j, E, e_)]
                    expr2 = 0
                    for flowInArc in network.seVehicleArcList:
                        if (I == flowInArc.to_space) and (E == flowInArc.to_electricity) and (
                                scenario_index == flowInArc.scenario) and (K == flowInArc.odIndex):
                            j = flowInArc.from_space
                            e_ = flowInArc.from_electricity
                            expr2 += X_dict[(scenario_index, K, j, I, e_, E)]
                    expr = expr1 - expr2
                    num += 1
                    vehicleRoutingCons[(od_index,scenario_index,I,E)] = subproblem.addConstr(expr == 1, f'C1_{num}')

    # Flow balance constraint (sink)
    for od_index in range(0, len(network.odDemandList)):
        for scenario_index in network.scenarioList:
            for _ in network.seNodeList:
                _index = network.seNodeList.index(_)
                I = _.space
                E = _.electricity
                K = _.odIndex
                if (I, E, K) == (network.super_sink, 0, od_index):
                    expr1 = 0
                    for flowOutArc in network.seVehicleArcList:
                        if (I == flowOutArc.from_space) and (E == flowOutArc.from_electricity) and (
                                scenario_index == flowOutArc.scenario) and (K == flowOutArc.odIndex):
                            j = flowOutArc.to_space
                            e_ = flowOutArc.to_electricity
                            expr1 += X_dict[(scenario_index, K, I, j, E, e_)]
                    expr2 = 0
                    for flowInArc in network.seVehicleArcList:
                        if (I == flowInArc.to_space) and (E == flowInArc.to_electricity) and (
                                scenario_index == flowInArc.scenario) and (K == flowInArc.odIndex):
                            j = flowInArc.from_space
                            e_ = flowInArc.from_electricity
                            expr2 += X_dict[(scenario_index, K, j, I, e_, E)]
                    expr = expr1 - expr2
                    num += 1
                    vehicleRoutingCons[(od_index,scenario_index,I,E)] = subproblem.addConstr(expr == -1, f'C1_{num}')

    # Flow balance constraint (physical nodes)
    for od_index in range(0, len(network.odDemandList)):
        for S in network.scenarioList:
            for _ in network.seNodeList:
                _index = network.seNodeList.index(_)
                I = _.space
                E = _.electricity
                K = _.odIndex
                if K == -1:
                    expr1 = 0
                    for flowOutArc in network.seVehicleArcList:
                        if (I == flowOutArc.from_space) and (E == flowOutArc.from_electricity) and (
                                S == flowOutArc.scenario) and (od_index == flowOutArc.odIndex):
                            j = flowOutArc.to_space
                            e_ = flowOutArc.to_electricity
                            expr1 += X_dict.get((S, od_index, I, j, E, e_), 0)
                    expr2 = 0
                    for flowInArc in network.seVehicleArcList:
                        if (I == flowInArc.to_space) and (E == flowInArc.to_electricity) and (
                                S == flowInArc.scenario) and (od_index == flowInArc.odIndex):
                            j = flowInArc.from_space
                            e_ = flowInArc.from_electricity
                            expr2 += X_dict.get((S, od_index, j, I, e_, E), 0)
                    expr = expr1 - expr2
                    num += 1
                    vehicleRoutingCons[(od_index, S, I, E)] = subproblem.addConstr(expr == 0, f'C1_{(S, od_index, I, E)}')

    toc = time.time()
    
    ticCal = time.time()
    subproblem.optimize()
    tocCal = time.time()
    
    return X_dict, chargingLogicCons, vehicleRoutingCons, subproblem, toc - tic, tocCal - ticCal


def bendersDecomposition(yKernal, mastProblem, initial_yBar, initial_UB,initial_LB,Iteration, network,TimeLimit):
    """
    Stabilized single-cut Benders decomposition algorithm
    Generates aggregate cuts across all scenarios using both extreme points and interior points
    """
    subproblem = 0
    iter=0
    currentUB = initial_UB
    currentLB = initial_LB
    localUB_lst = [currentUB]
    localLB_lst = [currentLB]
    yBarDict = {}
    iterationTimeCostLst = []
    masterTimeCostLst = []
    SPreformulateTimeCostLst = []
    subproblmTimeCostLst = []
    totalTime = 0

    while (currentUB - currentLB >= 1e-6) and (iter <= Iteration) and (totalTime <= TimeLimit):
        if iter == 0:
            tic_iter = time.time()
            currentLB = initial_LB
            localLB_lst.append(currentLB)
            
            # Update interior point
            for key, val in yKernal.items():
                yKernal[key] = 0.5 * (val + initial_yBar[key])
            
            # Generate cuts from extreme points
            X_dict, chargingLogicCons, vehicleRoutingCons,subproblem, reformulateCost,SPcalculateCost = modelAndSolveSubproblem(initial_yBar, network)
            SPreformulateTimeCostLst.append(reformulateCost)
            subproblmTimeCostLst.append(SPcalculateCost)

            if subproblem.status == GRB.INFEASIBLE:
                currentUB = localUB_lst[-1]
                localUB_lst.append(currentUB)
                print("Iteration", iter, ": Subproblem infeasible, adding extreme point feasibility cut\n")
                feasibleCut_extreme = 0
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        feasibleCut_extreme += vehicleRoutingCons[(od_index, scenario_index,network.super_source,0)].farkasdual
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        feasibleCut_extreme -= vehicleRoutingCons[(od_index, scenario_index,network.super_sink,0)].farkasdual
                for physicalNode_index in network.physicalNodeList:
                    for od_index in range(0, len(network.odDemandList)):
                        for scenario_index in network.scenarioList:
                            feasibleCut_extreme += mastProblem.M*mastProblem.variableYDict[(scenario_index, physicalNode_index)]*chargingLogicCons[(physicalNode_index, od_index, scenario_index)].farkasdual
                mastProblem.model.addConstr(feasibleCut_extreme >= 0)
                mastProblem.model.update()

            elif subproblem.status == GRB.OPTIMAL:
                subObjValue = subproblem.objval
                masterObjValue = 0
                for scenario_index in mastProblem.scenarioLst:
                    p_s = 1 / (len(mastProblem.scenarioLst))
                    for physicalNode_index in mastProblem.physicalNodeLst:
                        masterObjValue += initial_yBar[(scenario_index, physicalNode_index)] * network.fixed_cost * p_s * (1 - network.alpha)
                currentUB = masterObjValue + subObjValue

                localUB_lst.append(currentUB)
                print("Iteration", iter, ": Subproblem feasible, adding extreme point optimality cut\n")
                optimalCut_extreme = 0
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        optimalCut_extreme += vehicleRoutingCons[(od_index, scenario_index, network.super_source, 0)].pi
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        optimalCut_extreme -= vehicleRoutingCons[(od_index, scenario_index, network.super_sink, 0)].pi
                for physicalNode_index in network.physicalNodeList:
                    for od_index in range(0, len(network.odDemandList)):
                        for scenario_index in network.scenarioList:
                            optimalCut_extreme += mastProblem.M * mastProblem.variableYDict[(scenario_index, physicalNode_index)] * chargingLogicCons[(physicalNode_index, od_index, scenario_index)].pi

                mastProblem.model.addConstr(optimalCut_extreme <= mastProblem.q)
                mastProblem.model.update()

            # Generate cuts from interior points (stabilization)
            relsults = modelAndSolveSubproblem(yKernal, network)
            chargingLogicCons, vehicleRoutingCons,stableProblem = relsults[1], relsults[2], relsults[3]
            
            if stableProblem.status == GRB.INFEASIBLE:
                print("Iteration", iter, ": Interior point subproblem infeasible, adding feasibility cut\n")
                feasibleCut_interior = 0
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        feasibleCut_interior += vehicleRoutingCons[(od_index, scenario_index, network.super_source, 0)].farkasdual
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        feasibleCut_interior -= vehicleRoutingCons[(od_index, scenario_index, network.super_sink, 0)].farkasdual
                for physicalNode_index in network.physicalNodeList:
                    for od_index in range(0, len(network.odDemandList)):
                        for scenario_index in network.scenarioList:
                            feasibleCut_interior += mastProblem.M * mastProblem.variableYDict[(scenario_index, physicalNode_index)] * chargingLogicCons[(physicalNode_index, od_index, scenario_index)].farkasdual

                mastProblem.model.addConstr(feasibleCut_interior >= 0)
                mastProblem.model.update()

            elif stableProblem.status == GRB.OPTIMAL:
                print("Iteration", iter, ": Interior point subproblem feasible, adding optimality cut\n")
                optimalCut_interior = 0
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        optimalCut_interior += vehicleRoutingCons[(od_index, scenario_index, network.super_source, 0)].pi
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        optimalCut_interior -= vehicleRoutingCons[(od_index, scenario_index, network.super_sink, 0)].pi
                for physicalNode_index in network.physicalNodeList:
                    for od_index in range(0, len(network.odDemandList)):
                        for scenario_index in network.scenarioList:
                            optimalCut_interior += mastProblem.M * mastProblem.variableYDict[(scenario_index, physicalNode_index)] * chargingLogicCons[(physicalNode_index, od_index, scenario_index)].pi

                mastProblem.model.addConstr(optimalCut_interior <= mastProblem.q)
                mastProblem.model.update()

            yBarDict = {}
            tic_master = time.time()
            mastProblem.model.optimize()
            toc_master = time.time()
            print('Master problem solve time:', toc_master - tic_master)
            masterTimeCostLst.append(toc_master - tic_master)
            
            if mastProblem.model.status == GRB.INFEASIBLE:
                print("Master problem is infeasible! Check the cut")
                
            for scenario_index in network.scenarioList:
                for physicalNode_index in network.physicalNodeList:
                    yBarDict[(scenario_index, physicalNode_index)] = mastProblem.variableYDict[(scenario_index, physicalNode_index)].x

            toc_iter = time.time()
            iterationTimeCostLst.append(toc_iter - tic_iter)
            totalTime = sum(iterationTimeCostLst)
            iter += 1

        if iter >= 1:
            tic_iter = time.time()
            currentLB = mastProblem.model.objval
            localLB_lst.append(currentLB)

            # Update interior point
            for key, val in yKernal.items():
                yKernal[key] = 0.5 * (val + yBarDict[key])
                
            # Generate cuts from extreme points
            X_dict, chargingLogicCons, vehicleRoutingCons, subproblem, reformulateCost, SPcalculateCost = modelAndSolveSubproblem(yBarDict, network)
            SPreformulateTimeCostLst.append(reformulateCost)
            subproblmTimeCostLst.append(SPcalculateCost)

            if subproblem.status == GRB.INFEASIBLE:
                currentUB = localUB_lst[-1]
                localUB_lst.append(currentUB)
                print("Iteration", iter, ": Subproblem infeasible, adding extreme point feasibility cut\n")
                feasibleCut_extreme = 0
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        feasibleCut_extreme += vehicleRoutingCons[(od_index, scenario_index, network.super_source, 0)].farkasdual
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        feasibleCut_extreme -= vehicleRoutingCons[(od_index, scenario_index, network.super_sink, 0)].farkasdual
                for physicalNode_index in network.physicalNodeList:
                    for od_index in range(0, len(network.odDemandList)):
                        for scenario_index in network.scenarioList:
                            feasibleCut_extreme += mastProblem.M * mastProblem.variableYDict[(scenario_index, physicalNode_index)] * chargingLogicCons[(physicalNode_index, od_index, scenario_index)].farkasdual
                mastProblem.model.addConstr(feasibleCut_extreme >= 0)
                mastProblem.model.update()

            elif subproblem.status == GRB.OPTIMAL:
                subObjValue = subproblem.objval
                masterObjValue = 0
                for scenario_index in mastProblem.scenarioLst:
                    p_s = 1 / (len(mastProblem.scenarioLst))
                    for physicalNode_index in mastProblem.physicalNodeLst:
                        masterObjValue += yBarDict[(scenario_index, physicalNode_index)] * network.fixed_cost * p_s * (1 - network.alpha)
                currentUB = masterObjValue + subObjValue

                localUB_lst.append(currentUB)
                print("Iteration", iter, ": Subproblem feasible, adding extreme point optimality cut\n")
                optimalCut_extreme = 0
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        optimalCut_extreme += vehicleRoutingCons[(od_index, scenario_index, network.super_source, 0)].pi
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        optimalCut_extreme -= vehicleRoutingCons[(od_index, scenario_index, network.super_sink, 0)].pi
                for physicalNode_index in network.physicalNodeList:
                    for od_index in range(0, len(network.odDemandList)):
                        for scenario_index in network.scenarioList:
                            optimalCut_extreme += mastProblem.M * mastProblem.variableYDict[(scenario_index, physicalNode_index)] * chargingLogicCons[(physicalNode_index, od_index, scenario_index)].pi
                mastProblem.model.addConstr(optimalCut_extreme <= mastProblem.q)
                mastProblem.model.update()

            # Generate cuts from interior points (stabilization)
            relsults = modelAndSolveSubproblem(yKernal, network)
            chargingLogicCons, vehicleRoutingCons, stableProblem = relsults[1], relsults[2], relsults[3]
            
            if stableProblem.status == GRB.INFEASIBLE:
                print("Iteration", iter, ": Interior point subproblem infeasible, adding feasibility cut\n")
                feasibleCut_interior = 0
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        feasibleCut_interior += vehicleRoutingCons[(od_index, scenario_index, network.super_source, 0)].farkasdual
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        feasibleCut_interior -= vehicleRoutingCons[(od_index, scenario_index, network.super_sink, 0)].farkasdual
                for physicalNode_index in network.physicalNodeList:
                    for od_index in range(0, len(network.odDemandList)):
                        for scenario_index in network.scenarioList:
                            feasibleCut_interior += mastProblem.M * mastProblem.variableYDict[(scenario_index, physicalNode_index)] * chargingLogicCons[(physicalNode_index, od_index, scenario_index)].farkasdual

                mastProblem.model.addConstr(feasibleCut_interior >= 0)
                mastProblem.model.update()

            elif stableProblem.status == GRB.OPTIMAL:
                print("Iteration", iter, ": Interior point subproblem feasible, adding optimality cut\n")
                optimalCut_interior = 0
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        optimalCut_interior += vehicleRoutingCons[(od_index, scenario_index,network.super_source,0)].pi
                for scenario_index in network.scenarioList:
                    for od_index in range(0, len(network.odDemandList)):
                        optimalCut_interior -= vehicleRoutingCons[(od_index, scenario_index,network.super_sink,0)].pi
                for physicalNode_index in network.physicalNodeList:
                    for od_index in range(0, len(network.odDemandList)):
                        for scenario_index in network.scenarioList:
                            optimalCut_interior += mastProblem.M*mastProblem.variableYDict[(scenario_index, physicalNode_index)]*chargingLogicCons[(physicalNode_index, od_index, scenario_index)].pi

                mastProblem.model.addConstr(optimalCut_interior <= mastProblem.q)
                mastProblem.model.update()

            yBarDict = {}
            tic_master = time.time()
            mastProblem.model.optimize()
            toc_master = time.time()
            print('Master problem solve time:', toc_master - tic_master)
            masterTimeCostLst.append(toc_master - tic_master)
            
            if mastProblem.model.status == GRB.INFEASIBLE:
                print("Master problem is infeasible! Check the cut")
                
            for scenario_index in network.scenarioList:
                for physicalNode_index in network.physicalNodeList:
                    yBarDict[(scenario_index, physicalNode_index)] = mastProblem.variableYDict[
                        (scenario_index, physicalNode_index)].x

            toc_iter = time.time()
            iterationTimeCostLst.append(toc_iter - tic_iter)
            totalTime = sum(iterationTimeCostLst)
            iter += 1

    return subproblem,mastProblem,localUB_lst,localLB_lst,iterationTimeCostLst,masterTimeCostLst,SPreformulateTimeCostLst,subproblmTimeCostLst,yBarDict,iter,totalTime


def report(mastProblem, yBarDict, network):
    """
    Output optimal solutions for subproblem and master problem
    """
    mastProblem.model.optimize()
    print("               *** Solution Results ***               ")
    print("Optimal value: %.6f" % mastProblem.model.objval)
    print("Optimal solution:")

    varLst = mastProblem.model.getVars()
    for _ in varLst:
        name = _.varName
        k = name.split('_')
        if k[0] == 'Y' and abs(_.x) > 1e-6:
            s = k[1]
            i = k[2]
            print(" constructY[%d][%d] = %.0f" % (int(s), int(i), _.x))

    print()
    subproblem = modelAndSolveSubproblem(yBarDict, network)[3]
    varLst_SP = subproblem.getVars()

    print(f"Subproblem objective value: {subproblem.objval}")
    print(f"Master problem Y part objective value: {mastProblem.model.objval}")
    print(f"Total objective value: {mastProblem.model.objval + subproblem.objval}")

    for _ in varLst_SP:
        name = _.varName
        k = name.split('_')
        if k[0] == 'X' and abs(_.x) > 1e-6:
            print("TransX[%d][%d][%d][%d][%d][%d] = %.6f" % (int(k[1]), int(k[2]), int(k[3]),int(k[4]),int(k[5]),int(k[6]), abs(_.x)))


def show(localUB_lst, localLB_lst):
    """
    Display upper and lower bound changes
    """
    plt.figure(figsize=(10, 6))

    plt.subplot(1, 2, 1)
    plt.title("Local Bounds (Benders Loop + Stable Cut)")
    plt.plot(localUB_lst, color='red', label='Local Upper Bound')
    plt.plot(localLB_lst, color='blue', label='Local Lower Bound')
    plt.xlabel("Iteration")
    plt.ylabel("Bounds")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.title("Global Bounds (Benders Loop + Stable Cut)")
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
    yKernal = {}
    for scenario_index in mastProblem.scenarioLst:
        for physicalNode_index in mastProblem.physicalNodeLst:
            initial_yBar[(scenario_index, physicalNode_index)] = 0
            yKernal[(scenario_index, physicalNode_index)] = 1  # Interior point must be inside convex hull

    tic = time.time()
    subproblem, mastProblem, localUB_lst, localLB_lst, iterationTimeCostLst, masterTimeCostLst, SPreformulateTimeCostLst, subproblmTimeCostLst, yBarLst, iter, totalTime = bendersDecomposition(yKernal, mastProblem, initial_yBar, initial_UB, initial_LB, Iteration, se_network, TimeLimit)
    toc = time.time()
    print("Total computation time:", sum(masterTimeCostLst) + sum(subproblmTimeCostLst))
    print('localUB_lst',localUB_lst)
    print('localLB_lst', localLB_lst)
    report(mastProblem, yBarLst, se_network)
    print(f"Runtime: {toc - tic} seconds")
    show(localUB_lst, localLB_lst)
