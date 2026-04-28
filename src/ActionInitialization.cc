#include "ActionInitialization.hh"

#include "DetectorConstruction.hh"
#include "EventAction.hh"
#include "PrimaryGeneratorAction.hh"
#include "RunAction.hh"
#include "SteppingAction.hh"

#include <G4VUserPrimaryGeneratorAction.hh>

ActionInitialization::ActionInitialization(const DetectorConstruction* det) : fDet(det) {}

void ActionInitialization::Build() const {
  SetUserAction(new PrimaryGeneratorAction());

  auto* run_action = new RunAction();
  SetUserAction(run_action);

  auto* event_action = new EventAction();
  SetUserAction(event_action);

  SetUserAction(new SteppingAction(fDet, event_action));
}

