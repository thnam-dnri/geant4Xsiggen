#include "RunAction.hh"

#include <G4AnalysisManager.hh>
#include <G4GenericMessenger.hh>
#include <G4Run.hh>

RunAction::RunAction() {
  fMessenger = new G4GenericMessenger(this, "/siggen/run/", "Run output controls");
  fMessenger->DeclareProperty("output", fOutput, "ROOT output path without extension");
}

RunAction::~RunAction() {
  delete fMessenger;
  fMessenger = nullptr;
}

void RunAction::BeginOfRunAction(const G4Run*) {
  auto* man = G4AnalysisManager::Instance();

  // ROOT output: convenient for large stats + MT ntuple merging.
  man->SetVerboseLevel(1);
  man->SetDefaultFileType("root");
  man->SetNtupleMerging(true);
  man->SetFileName(fOutput);

  man->CreateNtuple("events", "event-level totals");
  man->CreateNtupleIColumn("event_id");
  man->CreateNtupleDColumn("E_primary");    // keV
  man->CreateNtupleDColumn("E_dep_truth");  // keV
  man->CreateNtupleIColumn("raw_label");    // 0=compton/partial, 1=photopeak, 2=SE, 3=DE
  man->CreateNtupleIColumn("label");        // binary: 1=photopeak, 0=other
  man->CreateNtupleIColumn("n_hits");       // number of stored edep steps for this event
  man->FinishNtuple();

  man->CreateNtuple("hits", "step-level energy deposits inside HPGeCrystal");
  man->CreateNtupleIColumn("event_id");
  man->CreateNtupleDColumn("x_mm");
  man->CreateNtupleDColumn("y_mm");
  man->CreateNtupleDColumn("z_mm");
  man->CreateNtupleDColumn("edep_keV");
  man->CreateNtupleIColumn("track_id");
  man->CreateNtupleIColumn("parent_id");
  man->CreateNtupleSColumn("process");
  man->FinishNtuple();

  man->OpenFile();
}

void RunAction::EndOfRunAction(const G4Run*) {
  auto* man = G4AnalysisManager::Instance();
  man->Write();
  man->CloseFile();
}
