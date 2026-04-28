#pragma once

#include <G4UserRunAction.hh>
#include <G4String.hh>

class G4Run;
class G4GenericMessenger;

class RunAction final : public G4UserRunAction {
 public:
  RunAction();
  ~RunAction() override;

  void BeginOfRunAction(const G4Run* run) override;
  void EndOfRunAction(const G4Run* run) override;

 private:
  G4GenericMessenger* fMessenger = nullptr;
  G4String fOutput = "output/sim";
};
