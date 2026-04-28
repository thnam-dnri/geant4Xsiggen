#include "ActionInitialization.hh"
#include "DetectorConstruction.hh"

#include <G4PhysListFactory.hh>
#include <G4RunManagerFactory.hh>
#include <G4UImanager.hh>
#include <G4UIExecutive.hh>
#include <G4VisExecutive.hh>

int main(int argc, char** argv) {
  // Keep it serial by default: easiest for geometry debugging and produces a single CSV output.
  // (Tasking/MT mode writes per-thread ntuples and CSV cannot merge them.)
  auto* run_manager = G4RunManagerFactory::CreateRunManager(G4RunManagerType::SerialOnly);

  auto* det = new DetectorConstruction();
  run_manager->SetUserInitialization(det);

  G4PhysListFactory phys_factory;
  auto* phys = phys_factory.GetReferencePhysList("FTFP_BERT");
  run_manager->SetUserInitialization(phys);

  run_manager->SetUserInitialization(new ActionInitialization(det));
  run_manager->Initialize();

  auto* ui_manager = G4UImanager::GetUIpointer();

  if (argc == 1) {
    G4UIExecutive ui(argc, argv);
    G4VisExecutive vis;
    vis.Initialize();
    ui_manager->ApplyCommand("/control/execute macros/vis.mac");
    ui.SessionStart();
  } else {
    G4String macro = argv[1];
    ui_manager->ApplyCommand("/control/execute " + macro);
  }

  delete run_manager;
  return 0;
}
