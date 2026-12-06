#include <iostream>

#include "G4RunManager.hh"
#include "G4UImanager.hh"
#include "G4UIExecutive.hh"
#include "G4VisManager.hh"
#include "G4VisExecutive.hh"
#include"G4ScoringManager.hh"

#include "DetectorConstruction.hh"
#include "PhysicsList.hh"
#include "ActionInitialization.hh"
#include "SensitiveDetector.hh"


int main(int argc, char** argv) 
{
    G4RunManager *runManager = new G4RunManager();
    runManager->SetUserInitialization(new DetectorConstruction());
    runManager->SetUserInitialization(new PhysicsList());
    runManager->SetUserInitialization(new ActionInitialization());
    runManager->Initialize();

    G4UImanager *UIManager = G4UImanager::GetUIpointer();

    if (argc > 1) {
        // Batch mode: execute the supplied macro file, no GUI
        G4String command  = "/control/execute ";
        G4String fileName = argv[1];
        UIManager->ApplyCommand(command + fileName);
    } else {
        // Interactive mode: open visualization
        G4UIExecutive *ui = new G4UIExecutive(argc, argv);
        G4VisManager *visManager = new G4VisExecutive();
        visManager->Initialize();

        UIManager->ApplyCommand("/vis/open OGL 600x600-0+0");
        UIManager->ApplyCommand("/vis/viewer/set/viewpointVector -1 0 0");
        UIManager->ApplyCommand("/vis/viewer/set/lightsVector -1 0 0");
        UIManager->ApplyCommand("/vis/drawVolume");
        UIManager->ApplyCommand("/vis/viewer/set/autoRefresh true");
        UIManager->ApplyCommand("/vis/scene/add/trajectories smooth");
        //UIManager->ApplyCommand("/vis/scene/endOfEventAction accumulate");
        UIManager->ApplyCommand("/vis/viewer/set/style wireframe");
        UIManager->ApplyCommand("/vis/viewer/set/auxiliaryEdge true");
        UIManager->ApplyCommand("/vis/viewer/set/lineSegmentsPerCircle 20");
        UIManager->ApplyCommand("/vis/viewer/set/globalLineWidthScale 4");

        UIManager->ApplyCommand("/control/execute vis.mac");
        //UIManager->ApplyCommand("/run/beamOn 10000");
        ui->SessionStart();

        delete ui;
        delete visManager;
    }

    delete runManager;
    return 0;
}