#pragma once

#include <G4String.hh>
#include <G4VUserPrimaryGeneratorAction.hh>

class G4ParticleGun;
class G4Event;
class G4GenericMessenger;

class PrimaryGeneratorAction final : public G4VUserPrimaryGeneratorAction {
 public:
  PrimaryGeneratorAction();
  ~PrimaryGeneratorAction() override;

  void GeneratePrimaries(G4Event* event) override;

 private:
  G4ParticleGun* fGun = nullptr;
  G4GenericMessenger* fMessenger = nullptr;
  G4String fSource = "cs137";
};
